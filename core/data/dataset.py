# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Pure dataset loading and preprocessing template (no ROS 2 or GUI deps)."""

from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_NUM_POINTS: int = 1024
INPUT_FRAME: str = "camera_optical_frame"
TARGET_FRAME: str = "camera_optical_frame"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def normalize_pointcloud(points: np.ndarray, num_points: int = DEFAULT_NUM_POINTS) -> np.ndarray:
    """Resample and zero-center a 3D point cloud.

    Args:
        points: shape=(M, 3), dtype=float32, frame=camera_optical_frame [m].
        num_points: Target point count N.

    Returns:
        Normalized point cloud: shape=(N, 3), dtype=float32, frame=camera_optical_frame [m].
    """
    pts = np.asarray(points, dtype=np.float32)  # (M, 3) [m] in camera_optical_frame
    num_raw = pts.shape[0]

    if num_raw >= num_points:
        indices = np.linspace(0, num_raw - 1, num_points, dtype=np.int64)
    else:
        indices = np.resize(np.arange(num_raw, dtype=np.int64), num_points)

    sampled = pts[indices]  # (N, 3) [m] in camera_optical_frame
    centroid = sampled.mean(axis=0, keepdims=True)  # (1, 3) [m] in camera_optical_frame
    return sampled - centroid  # (N, 3) [m] in camera_optical_frame


class SamplePointCloudDataset(Dataset):
    """Template PyTorch Dataset returning fixed-size point clouds and target offsets."""

    def __init__(self, data_dir: str | Path, num_points: int = DEFAULT_NUM_POINTS, length: int = 32) -> None:
        self.data_dir = Path(data_dir)
        self.num_points = num_points
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load one sample (stubbed with synthetic data when files are absent).

        Args:
            idx: Sample index.

        Returns:
            Dict containing:
                - "points": shape=(N, 3), dtype=float32, frame=camera_optical_frame [m].
                - "target": shape=(3,), dtype=float32, frame=camera_optical_frame [m].
        """
        rng = np.random.default_rng(seed=idx)
        raw_points = rng.standard_normal((self.num_points + 128, 3)).astype(np.float32)  # (M, 3) [m] in camera_optical_frame
        points = normalize_pointcloud(raw_points, self.num_points)  # (N, 3) [m] in camera_optical_frame
        target = points.mean(axis=0).astype(np.float32)  # (3,) [m] in camera_optical_frame

        return {
            "points": torch.from_numpy(points),  # (N, 3) float32 in camera_optical_frame
            "target": torch.from_numpy(target),  # (3,) float32 in camera_optical_frame
        }


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    dataset = SamplePointCloudDataset(data_dir="data/train", num_points=DEFAULT_NUM_POINTS, length=4)
    sample = dataset[0]
    print(f"points: {tuple(sample['points'].shape)} {sample['points'].dtype} ({INPUT_FRAME})")
    print(f"target: {tuple(sample['target'].shape)} {sample['target'].dtype} ({TARGET_FRAME})")
