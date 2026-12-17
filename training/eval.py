# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Evaluation entry point using the shared core.predictor.Predictor."""

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

from core.data.dataset import SamplePointCloudDataset
from core.predictor import Predictor

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_CONFIG_PATH: str = "configs/model.yaml"
EVAL_FRAME: str = "camera_optical_frame"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML evaluation configuration.

    Args:
        config_path: Path to model.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate(config_path: str | Path) -> Dict[str, float]:
    """Evaluate Predictor over the validation dataset.

    Args:
        config_path: Path to model.yaml.

    Returns:
        Metrics dict containing "rmse_m" and "num_samples".
    """
    cfg = load_config(config_path)
    dataset = SamplePointCloudDataset(
        data_dir=cfg["paths"]["val_data_dir"],
        num_points=int(cfg["model"]["num_points"]),
        length=16,
    )
    predictor = Predictor(model_config_path=config_path, extrinsic_4x4=np.eye(4, dtype=np.float32))

    sq_errors = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        points_np = sample["points"].numpy()  # (N, 3) float32 [m] in camera_optical_frame
        target_np = sample["target"].numpy()  # (3,) float32 [m] in camera_optical_frame

        pred_np = predictor.predict(points_np)  # (3,) float32 [m] in camera_optical_frame (identity extrinsic)
        sq_errors.append(np.sum((pred_np - target_np) ** 2))

    rmse_m = float(np.sqrt(np.mean(sq_errors)))
    return {"rmse_m": rmse_m, "num_samples": float(len(dataset))}


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Predictor on validation set.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    metrics = evaluate(args.config)
    print(f"Evaluation ({EVAL_FRAME}): rmse_m={metrics['rmse_m']:.6f}, n={int(metrics['num_samples'])}")
