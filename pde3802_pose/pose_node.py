#!/usr/bin/env python3
"""Main ROS 2 node: USB camera -> 5 object poses -> one TF frame per object.

Only one program can open the camera, so this node reads it and runs both detectors
on every frame:
    ArucoPoseDetector   objects 1-2, settings in config/aruco_objects.yaml
    ColourPoseDetector  objects 3-5, settings in config/colour_objects.yaml

Each detection is broadcast as a TF transform  camera_optical_frame -> <object frame>.
The launch file adds the fixed transform  camera_link -> camera_optical_frame,  so in
RViz every object appears relative to the camera. While something subscribes to
/object_pose/image, an annotated camera image is published there too.

    ros2 launch pde3802_pose pose_demo.launch.py
"""
import glob
import os
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster

from pde3802_pose import pose_utils as pu
from pde3802_pose.aruco_detector import ArucoPoseDetector
from pde3802_pose.colour_detector import ColourPoseDetector

CONFIG_DIR = os.path.join(get_package_share_directory('pde3802_pose'), 'config')


def find_camera():
    # The by-id path stays the same even if the camera is re-plugged and gets a new /dev/videoN
    paths = sorted(glob.glob('/dev/v4l/by-id/*video-index0'))
    return paths[0] if paths else 0


class PoseNode(Node):

    def __init__(self):
        super().__init__('pose_node')

        # Parameters (change with: --ros-args -p name:=value)
        self.declare_parameter('aruco_config', os.path.join(CONFIG_DIR, 'aruco_objects.yaml'))
        self.declare_parameter('colour_config', os.path.join(CONFIG_DIR, 'colour_objects.yaml'))
        self.declare_parameter('calib_file', os.path.join(CONFIG_DIR, 'calib.npz'))
        self.declare_parameter('device', '')            # '' = find the USB camera automatically
        self.declare_parameter('fps', 15.0)
        self.declare_parameter('parent_frame', 'camera_optical_frame')
        self.declare_parameter('publish_image', True)
        self.declare_parameter('image_scale', 0.5)      # smaller debug image = less CPU

        calib = self.param('calib_file')
        self.parent_frame = self.param('parent_frame')
        self.publish_image = bool(self.param('publish_image'))
        self.image_scale = float(self.param('image_scale'))

        # Detectors (pure OpenCV, see aruco_detector.py and colour_detector.py)
        self.aruco = ArucoPoseDetector(self.param('aruco_config'), calib)
        self.colour = ColourPoseDetector(self.param('colour_config'), calib)
        frames = [m['frame'] for m in self.aruco.markers.values()]
        frames += [o['frame'] for o in self.colour.objects.values()]
        if len(set(frames)) != len(frames):
            raise RuntimeError(f'Every object needs its own TF frame name, got {frames}')
        self.get_logger().info(f'Object frames: {", ".join(frames)}')

        # Camera
        device = self.param('device') or find_camera()
        if isinstance(device, str) and device.isdigit():
            device = int(device)
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always use the newest frame
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open camera {device}. Close any other program using it.')
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'Camera {device} open at {w}x{h}')

        # The calibration is only valid at the resolution it was made at
        c = np.load(calib)
        if 'width' in c.files and (int(c['width']), int(c['height'])) != (w, h):
            self.get_logger().warn(f'calib.npz is for {int(c["width"])}x{int(c["height"])} '
                                   f'but the camera gives {w}x{h}: poses will be wrong')

        # Outputs
        self.tf_broadcaster = TransformBroadcaster(self)
        self.image_pub = self.create_publisher(Image, 'object_pose/image', 1)
        self.n_frames = 0
        self.t_start = time.time()
        self.timer = self.create_timer(1.0 / float(self.param('fps')), self.tick)

    def param(self, name):
        return self.get_parameter(name).value

    def to_transform(self, d, stamp):
        """Detection -> TransformStamped  parent_frame -> d.frame."""
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.parent_frame
        msg.child_frame_id = d.frame
        msg.transform.translation.x = float(d.tvec[0])
        msg.transform.translation.y = float(d.tvec[1])
        msg.transform.translation.z = float(d.tvec[2])
        msg.transform.rotation.x = float(d.quat[0])
        msg.transform.rotation.y = float(d.quat[1])
        msg.transform.rotation.z = float(d.quat[2])
        msg.transform.rotation.w = float(d.quat[3])
        return msg

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('No camera frame', throttle_duration_sec=2.0)
            return
        stamp = self.get_clock().now().to_msg()
        self.n_frames += 1

        # Same camera image for all 5 objects
        aruco_dets = self.aruco.detect(frame)
        colour_dets = self.colour.detect(frame)
        detections = aruco_dets + colour_dets

        if detections:
            self.tf_broadcaster.sendTransform([self.to_transform(d, stamp) for d in detections])

        # Pose of every visible object (x, y, z, roll, pitch, yaw) every 2 s in the terminal
        fps = self.n_frames / (time.time() - self.t_start)
        lines = [f'{fps:.1f} FPS, {len(detections)}/5 objects']
        for d in detections:
            roll, pitch, yaw = pu.rvec_to_euler_deg(d.rvec)
            lines.append(f'  {d.frame:15s} x={d.tvec[0]:+.3f} y={d.tvec[1]:+.3f} z={d.tvec[2]:.3f} m  '
                         f'roll={roll:+6.1f} pitch={pitch:+6.1f} yaw={yaw:+6.1f} deg')
        self.get_logger().info('\n'.join(lines), throttle_duration_sec=2.0)

        # Annotated image, only drawn when someone (e.g. RViz) is watching
        if self.publish_image and self.image_pub.get_subscription_count() > 0:
            self.aruco.draw(frame, aruco_dets)
            self.colour.draw(frame, colour_dets)
            if self.image_scale != 1.0:
                frame = cv2.resize(frame, None, fx=self.image_scale, fy=self.image_scale)
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self.parent_frame
            self.image_pub.publish(pu.fill_image_msg(msg, frame))

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main():
    rclpy.init()
    node = PoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
