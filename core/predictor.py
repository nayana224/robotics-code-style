# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Single inference entry point shared by training, ROS 2, and GUI layers."""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from core.data.dataset import normalize_pointcloud
from core.models.sample_net import SampleNet
from core.utils.coords import make_transform_matrix, transform_points

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_MODEL_CONFIG: str = "configs/model.yaml"
INPUT_FRAME: str = "camera_optical_frame"
OUTPUT_FRAME: str = "base_link"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
class Predictor:
    """Unified inference interface: predict(points) -> target_xyz."""

    def __init__(
        self,
        model_config_path: str | Path = DEFAULT_MODEL_CONFIG,
        extrinsic_4x4: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg: Dict[str, Any] = self._load_yaml(model_config_path)
        model_cfg = self.cfg["model"]

        requested_device = self.cfg.get("training", {}).get("device", "cpu")
        self.device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")
        self.num_points = int(model_cfg["num_points"])

        self.model = SampleNet(
            input_dim=int(model_cfg["input_dim"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            output_dim=int(model_cfg["output_dim"]),
        ).to(self.device)
        self.model.eval()

        ckpt_path = Path(self.cfg.get("paths", {}).get("checkpoint_path", ""))
        if ckpt_path.is_file():
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)

        # (4, 4) float32 transform from camera_optical_frame -> base_link
        self.extrinsic_4x4 = (
            extrinsic_4x4.astype(np.float32)
            if extrinsic_4x4 is not None
            else np.eye(4, dtype=np.float32)
        )

    @staticmethod
    def _load_yaml(path: str | Path) -> Dict[str, Any]:
        with Path(path).open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @torch.inference_mode()
    def predict(self, points: np.ndarray) -> np.ndarray:
        """Run end-to-end preprocessing, model forward pass, and frame transform.

        Args:
            points: shape=(M, 3), dtype=float32, frame=camera_optical_frame [m].

        Returns:
            Target position: shape=(3,), dtype=float32, frame=base_link [m].
        """
        norm_pts = normalize_pointcloud(points, self.num_points)  # (N, 3) [m] in camera_optical_frame
        tensor_pts = torch.from_numpy(norm_pts).unsqueeze(0).to(self.device)  # (1, N, 3) [m] in camera_optical_frame

        pred_cam = self.model(tensor_pts).squeeze(0).cpu().numpy().astype(np.float32)  # (3,) [m] in camera_optical_frame
        pred_base = transform_points(pred_cam, self.extrinsic_4x4)  # (3,) [m] in base_link
        return pred_base


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    t_base_cam = make_transform_matrix(translation_m=[0.15, 0.0, 0.45], rpy_rad=[0.0, 0.35, 0.0])  # (4, 4)
    predictor = Predictor(model_config_path=DEFAULT_MODEL_CONFIG, extrinsic_4x4=t_base_cam)
    dummy_cloud = np.random.randn(512, 3).astype(np.float32)  # (M, 3) [m] in camera_optical_frame
    target_xyz = predictor.predict(dummy_cloud)  # (3,) [m] in base_link
    print(f"Predicted target ({OUTPUT_FRAME}): shape={target_xyz.shape}, dtype={target_xyz.dtype}, val={target_xyz}")
