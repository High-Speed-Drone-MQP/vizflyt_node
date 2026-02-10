import json
import struct

import rclpy
from rclpy.node import Node
from VizFlyt2 import SplatRenderer
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
import numpy as np
from transforms3d.euler import quat2euler

CAM_HZ = 30


class VizFlytNode(Node):
    def __init__(self):
        super().__init__('vizflyt_node', namespace='quadrotor')
        self.get_logger().info('Hello VizFlyt!')
        self.position = None
        self.orientation_rpy = None
        self.declare_parameter('config_path', './data/P5_colmap_splat/P5_colmap/splatfacto/2025-11-17_120046/config.yml')
        self.declare_parameter('json_path', './data/render_settings/render_settings.json')
        self.declare_parameter('cam_hz', 30)
        self.config_path = self.get_parameter('config_path').value
        self.json_path = self.get_parameter('json_path').value
        self.cam_hz = self.get_parameter('cam_hz').value
        # Load camera intrinsics from render settings
        with open(self.json_path, 'r') as f:
            settings: dict = json.load(f)
        cam = settings['camera']
        self.img_size = cam['render_resolution']  # square image
        fov: float = cam['fov_radians']
        # focal length from FOV: f = (resolution / 2) / tan(fov / 2)
        self.fx = (self.img_size / 2.0) / np.tan(fov / 2.0)
        self.fy = self.fx
        self.cx = self.img_size / 2.0
        self.cy = self.img_size / 2.0
        self.get_logger().info(
            f'Camera intrinsics: fx={self.fx:.1f}, fy={self.fy:.1f}, '
            f'cx={self.cx:.1f}, cy={self.cy:.1f}, size={self.img_size}')

        # Precompute pixel coordinate grids for depth -> 3D projection
        u = np.arange(self.img_size, dtype=np.float32)
        v = np.arange(self.img_size, dtype=np.float32)
        self.u_grid, self.v_grid = np.meshgrid(u, v)

        self.timer1 = self.create_timer(1 / self.cam_hz, self.timer1_callback)
        self.renderer = SplatRenderer(config_path=self.config_path, json_path=self.json_path)
        self.qos_profile = rclpy.qos.QoSProfile(
            depth=1,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, 'odom', self.odom_callback, self.qos_profile)
        self.depth_pub = self.create_publisher(PointCloud2, '/depth_camera/points', self.qos_profile)

    def depth_to_pointcloud2(self, depth_map: np.ndarray, stamp) -> PointCloud2:
        """Convert a depth image to a PointCloud2 message in the camera frame.

        Uses pinhole camera model:
            Z = depth[v, u]
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy
        """
        depth = depth_map.astype(np.float32)

        # Mask out invalid (zero / inf / nan) depths
        valid = np.isfinite(depth) & (depth > 0.0)

        z = depth[valid]
        x = (self.u_grid[valid] - self.cx) * z / self.fx
        y = (self.v_grid[valid] - self.cy) * z / self.fy

        # Stack into (N, 3) float32 array
        points = np.stack([x, y, z], axis=-1).astype(np.float32)

        # Build PointCloud2 message
        msg = PointCloud2()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = 'depth_camera_link'

        msg.height = 1
        msg.width = points.shape[0]
        msg.is_dense = True
        msg.is_bigendian = False
        msg.point_step = 12  # 3 x float32
        msg.row_step = msg.point_step * msg.width
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.data = points.tobytes()

        return msg

    def timer1_callback(self) -> None:
        if self.position is None or self.orientation_rpy is None:
            return

        results = self.renderer.render(self.position, self.orientation_rpy)
        depth_map = results['depth']

        # Convert depth to PointCloud2 and publish
        stamp = self.get_clock().now().to_msg()
        pc2_msg = self.depth_to_pointcloud2(depth_map, stamp)
        self.depth_pub.publish(pc2_msg)

    def odom_callback(self, msg: Odometry) -> None:
        self.position = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])
        # transforms3d uses [w, x, y, z] quaternion order
        q = msg.pose.pose.orientation
        self.orientation_rpy = quat2euler([q.w, q.x, q.y, q.z], 'rzyx')

def main(args=None):
    rclpy.init(args=args)
    node = VizFlytNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()