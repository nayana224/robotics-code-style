# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Coordinate frame transformation utilities (pure NumPy)."""

from typing import Sequence

import numpy as np

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
CAMERA_OPTICAL_FRAME: str = "camera_optical_frame"
ROBOT_BASE_FRAME: str = "base_link"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def rpy_to_rotation_matrix(rpy_rad: Sequence[float]) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw) to a 3x3 rotation matrix.

    Args:
        rpy_rad: shape=(3,), dtype=float64/float32, [rad] (roll, pitch, yaw), frame=local.

    Returns:
        Rotation matrix R: shape=(3, 3), dtype=float32, frame=source->target.
    """
    roll, pitch, yaw = float(rpy_rad[0]), float(rpy_rad[1]), float(rpy_rad[2])
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)  # (3, 3)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)  # (3, 3)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)  # (3, 3)
    return (rz @ ry @ rx).astype(np.float32)  # (3, 3)


def make_transform_matrix(translation_m: Sequence[float], rpy_rad: Sequence[float]) -> np.ndarray:
    """Build a 4x4 homogeneous transform matrix T_target_source.

    Args:
        translation_m: shape=(3,), dtype=float32, [m] in target frame.
        rpy_rad: shape=(3,), dtype=float32, [rad] (roll, pitch, yaw).

    Returns:
        Transform matrix T: shape=(4, 4), dtype=float32, frame=source->target.
    """
    transform = np.eye(4, dtype=np.float32)  # (4, 4)
    transform[:3, :3] = rpy_to_rotation_matrix(rpy_rad)  # (3, 3)
    transform[:3, 3] = np.asarray(translation_m, dtype=np.float32)  # (3,) [m]
    return transform  # (4, 4)


def transform_points(points: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to 3D point(s).

    Args:
        points: shape=(N, 3) or (3,), dtype=float32, frame=source_frame [m].
        transform_4x4: shape=(4, 4), dtype=float32, frame=source_frame->target_frame.

    Returns:
        Transformed points: shape=(N, 3) or (3,), dtype=float32, frame=target_frame [m].
    """
    pts = np.asarray(points, dtype=np.float32)
    single_point = pts.ndim == 1
    if single_point:
        pts = pts[None, :]  # (1, 3) [m] in source_frame

    rot = transform_4x4[:3, :3]  # (3, 3)
    trans = transform_4x4[:3, 3]  # (3,) [m]
    transformed = (pts @ rot.T) + trans  # (N, 3) [m] in target_frame

    return transformed[0] if single_point else transformed


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    t_base_cam = make_transform_matrix(translation_m=[0.15, 0.0, 0.45], rpy_rad=[0.0, 0.35, 0.0])  # (4, 4)
    cam_pts = np.array([[0.0, 0.0, 1.0], [0.2, -0.1, 0.8]], dtype=np.float32)  # (2, 3) [m] in camera_optical_frame
    base_pts = transform_points(cam_pts, t_base_cam)  # (2, 3) [m] in base_link
    print(f"{CAMERA_OPTICAL_FRAME} -> {ROBOT_BASE_FRAME}: {base_pts.shape} {base_pts.dtype}\n{base_pts}")
