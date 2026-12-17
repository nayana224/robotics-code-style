# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""ROS 2 bridge node: WIRING table + lightweight buffer callbacks + run_loop()."""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from core.predictor import Predictor
from core.utils.coords import make_transform_matrix
from ros2_ws.src.robot_bridge.converters import pointcloud2_to_numpy, xyz_to_pose_stamped

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState, PointCloud2
    from std_msgs.msg import String
except ImportError:  # Allows syntax check and dry-run inspection outside ROS 2.
    rclpy = None
    Node = object  # type: ignore[misc, assignment]
    PointCloud2 = Any  # type: ignore[misc, assignment]
    JointState = Any  # type: ignore[misc, assignment]
    PoseStamped = Any  # type: ignore[misc, assignment]
    String = Any  # type: ignore[misc, assignment]

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_ROS_CONFIG: str = "configs/ros_topics.yaml"
DEFAULT_MODEL_CONFIG: str = "configs/model.yaml"

# +-----+-------------------------+---------------------------+----------------------+
# | DIR | CONFIG KEY              | MSG TYPE                  | FRAME                |
# +-----+-------------------------+---------------------------+----------------------+
# | SUB | topics.sub.pointcloud   | sensor_msgs/PointCloud2   | camera_optical_frame |
# | SUB | topics.sub.joint_states | sensor_msgs/JointState    | base_link            |
# | PUB | topics.pub.target_pose  | geometry_msgs/PoseStamped | base_link            |
# | PUB | topics.pub.debug_status | std_msgs/String           | N/A                  |
# +-----+-------------------------+---------------------------+----------------------+
WIRING_SCHEMA: Dict[str, Dict[str, str]] = {
    "sub": {
        "pointcloud": "sensor_msgs/PointCloud2",
        "joint_states": "sensor_msgs/JointState",
    },
    "pub": {
        "target_pose": "geometry_msgs/PoseStamped",
        "debug_status": "std_msgs/String",
    },
}


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file.

    Args:
        path: Path to YAML config.

    Returns:
        Parsed dictionary.
    """
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class RobotBridgeNode(Node):
    """Thin ROS 2 wrapper delegating all AI logic to core.predictor.Predictor."""

    def __init__(
        self,
        ros_config_path: str | Path = DEFAULT_ROS_CONFIG,
        model_config_path: str | Path = DEFAULT_MODEL_CONFIG,
    ) -> None:
        self.ros_cfg = load_yaml(ros_config_path)
        super().__init__(self.ros_cfg["node"]["name"])

        self.sensor_frame: str = self.ros_cfg["frames"]["sensor_frame"]
        self.base_frame: str = self.ros_cfg["frames"]["robot_base_frame"]
        qos_depth: int = int(self.ros_cfg["node"]["qos_depth"])
        rate_hz: float = float(self.ros_cfg["node"]["control_rate_hz"])

        ext = self.ros_cfg["extrinsics"]
        t_base_cam = make_transform_matrix(ext["translation_m"], ext["rotation_rpy_rad"])  # (4, 4)
        self.predictor = Predictor(model_config_path=model_config_path, extrinsic_4x4=t_base_cam)

        # Latest-message buffers populated exclusively by lightweight callbacks.
        self._latest_cloud_msg: Optional[PointCloud2] = None
        self._latest_joint_msg: Optional[JointState] = None

        sub_topics = self.ros_cfg["topics"]["sub"]
        pub_topics = self.ros_cfg["topics"]["pub"]

        self.create_subscription(PointCloud2, sub_topics["pointcloud"], self._cb_pointcloud, qos_depth)
        self.create_subscription(JointState, sub_topics["joint_states"], self._cb_joint_states, qos_depth)

        self.pub_target_pose = self.create_publisher(PoseStamped, pub_topics["target_pose"], qos_depth)
        self.pub_debug_status = self.create_publisher(String, pub_topics["debug_status"], qos_depth)

        self.create_timer(1.0 / rate_hz, self.run_loop)

    def _cb_pointcloud(self, msg: PointCloud2) -> None:
        """Buffer-only callback for incoming PointCloud2 (no heavy work)."""
        self._latest_cloud_msg = msg

    def _cb_joint_states(self, msg: JointState) -> None:
        """Buffer-only callback for incoming JointState (no heavy work)."""
        self._latest_joint_msg = msg

    def run_loop(self) -> None:
        """Main control loop: buffer -> convert -> core.predict -> publish."""
        if self._latest_cloud_msg is None:
            return

        cloud_msg = self._latest_cloud_msg
        points_cam: np.ndarray = pointcloud2_to_numpy(cloud_msg)  # (M, 3) float32 [m] in camera_optical_frame
        if points_cam.shape[0] == 0:
            return

        target_base: np.ndarray = self.predictor.predict(points_cam)  # (3,) float32 [m] in base_link

        now_stamp = self.get_clock().now().to_msg()
        pose_msg = xyz_to_pose_stamped(target_base, frame_id=self.base_frame, stamp=now_stamp)
        self.pub_target_pose.publish(pose_msg)

        status_msg = String()
        status_msg.data = f"ok frame={self.base_frame} xyz={target_base.round(4).tolist()}"
        self.pub_debug_status.publish(status_msg)


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main() -> None:
    if rclpy is None:
        cfg = load_yaml(DEFAULT_ROS_CONFIG)
        print(f"ROS 2 (rclpy) not installed. Loaded wiring config for node '{cfg['node']['name']}':")
        print(f"  SUB: {cfg['topics']['sub']}")
        print(f"  PUB: {cfg['topics']['pub']}")
        return

    rclpy.init()
    node = RobotBridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
