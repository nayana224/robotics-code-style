# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""ROS 2 message <-> NumPy/PyTorch conversion utilities (pure translation layer)."""

from typing import Any

import numpy as np

try:
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
except ImportError:  # Allows syntax check and unit stubs outside a ROS 2 environment.
    PoseStamped = Any  # type: ignore[misc, assignment]
    PointCloud2 = Any  # type: ignore[misc, assignment]
    point_cloud2 = None

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
POINTCLOUD_FIELDS: tuple[str, str, str] = ("x", "y", "z")
SENSOR_FRAME: str = "camera_optical_frame"
ROBOT_BASE_FRAME: str = "base_link"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def pointcloud2_to_numpy(msg: PointCloud2) -> np.ndarray:
    """Convert a ROS 2 PointCloud2 message into a dense (M, 3) float32 array.

    Args:
        msg: ROS 2 sensor_msgs/PointCloud2 in camera_optical_frame [m].

    Returns:
        Point cloud array: shape=(M, 3), dtype=float32, frame=camera_optical_frame [m].
    """
    if point_cloud2 is None:
        raise RuntimeError("sensor_msgs_py is required to unpack PointCloud2 messages.")

    raw = point_cloud2.read_points_numpy(msg, field_names=POINTCLOUD_FIELDS, skip_nans=True)
    points = np.asarray(raw, dtype=np.float32).reshape(-1, 3)  # (M, 3) [m] in camera_optical_frame
    return points


def xyz_to_pose_stamped(xyz: np.ndarray, frame_id: str, stamp: Any) -> PoseStamped:
    """Convert a 3D target vector into a ROS 2 geometry_msgs/PoseStamped.

    Args:
        xyz: shape=(3,), dtype=float32, frame=frame_id [m].
        frame_id: Target coordinate frame name (e.g., "base_link").
        stamp: ROS 2 builtin_interfaces/Time timestamp.

    Returns:
        geometry_msgs/PoseStamped with position=(x, y, z) [m] and identity orientation.
    """
    vec = np.asarray(xyz, dtype=np.float32).reshape(3)  # (3,) [m] in frame_id
    msg = PoseStamped()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.pose.position.x = float(vec[0])
    msg.pose.position.y = float(vec[1])
    msg.pose.position.z = float(vec[2])
    msg.pose.orientation.w = 1.0
    return msg


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    dummy_xyz = np.array([0.4, 0.1, 0.25], dtype=np.float32)  # (3,) [m] in base_link
    print(f"Converter stub ready: fields={POINTCLOUD_FIELDS}, sample={dummy_xyz.shape} in {ROBOT_BASE_FRAME}")
