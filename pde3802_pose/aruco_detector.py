#!/usr/bin/env python3
"""ArUco pose estimation for the 2 tagged objects (no ROS needed).

1. Detect the 4x4 tags in a grey frame, with sub-pixel corner refinement.
2. Keep only the tag IDs listed in config/aruco_objects.yaml.
3. solvePnP with SOLVEPNP_IPPE_SQUARE (made for square markers) and the measured
   tag size gives the tag pose relative to the camera.
4. Reject poses with a large re-projection error, optionally move the frame to the
   object centre, then smooth position and rotation to reduce jitter in RViz.

Tag frame (OpenCV convention): x to the right of the tag, y up the tag,
z out of the tag towards the camera.

Returns the same Detection objects as colour_detector.py, so pose_node.py can
publish both kinds of object the same way.
"""
import os

import cv2
import numpy as np
import yaml

from pde3802_pose import pose_utils as pu
from pde3802_pose.colour_detector import Detection


class ArucoPoseDetector:
    def __init__(self, config_path, calib_path=None):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        # A relative calib_file is looked up next to the config file
        if calib_path is None:
            calib_path = cfg.get('camera', {}).get('calib_file', 'calib.npz')
            if not os.path.isabs(calib_path):
                calib_path = os.path.join(os.path.dirname(os.path.abspath(config_path)), calib_path)
        self.K, self.dist = pu.load_calibration(calib_path)

        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg['dictionary']))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # steadier corners = steadier pose
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

        self.marker_length = float(cfg['marker_length_m'])
        self.max_reproj = float(cfg.get('max_reproj_px', 4.0))
        self.alpha = float(cfg.get('smoothing_alpha', 0.5))

        self.markers = {}
        for marker_id, m in cfg['markers'].items():
            self.markers[int(marker_id)] = {
                'frame': str(m['frame']),
                'depth': float(m.get('depth_m', 0.0)),
            }
        self.smoothers = {}  # one per tag ID

    def detect(self, frame_bgr):
        """Run on one BGR frame. Returns a list of Detection (one per known tag in view)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        seen = set()
        out = []

        if ids is not None:
            for c, marker_id in zip(corners, ids.flatten()):
                marker_id = int(marker_id)
                m = self.markers.get(marker_id)
                if m is None or marker_id in seen:
                    continue  # not one of our objects, or a duplicate print of the same ID
                res = pu.solve_marker_pose(c, self.marker_length, self.K, self.dist)
                if res is None:
                    continue
                rvec, tvec, err = res
                if err > self.max_reproj:
                    continue  # corners do not fit a flat square: bad detection
                seen.add(marker_id)

                rvec = rvec.reshape(3)
                t = tvec.reshape(3)
                if m['depth'] > 0:
                    # Tag z points towards the camera, so the object centre is along -z
                    R, _ = cv2.Rodrigues(rvec)
                    t = t + R @ np.array([0.0, 0.0, -m['depth'] / 2])
                q = pu.rvec_to_quaternion(rvec)

                if self.alpha > 0:
                    # PoseSmoother's alpha is the weight of the NEW value, hence 1 - alpha
                    sm = self.smoothers.setdefault(marker_id, pu.PoseSmoother(1.0 - self.alpha))
                    t, q = sm.update(t, q)

                out.append(Detection(name=f'aruco_{marker_id}', frame=m['frame'], tvec=t, rvec=rvec,
                                     quat=tuple(float(v) for v in q),
                                     corners=c.reshape(4, 2), reproj_err_px=err))

        # Forget the smoothing of tags that left the view, so they do not glide in from an old pose
        for marker_id in list(self.smoothers):
            if marker_id not in seen:
                del self.smoothers[marker_id]
        return out

    def draw(self, frame_bgr, detections):
        """Draw the tag outline, its axes and the distance for each detection."""
        half = self.marker_length / 2
        for d in detections:
            cv2.polylines(frame_bgr, [d.corners.astype(np.int32)], True, (0, 255, 0), 2)
            # Axes are drawn at the tag itself, where solvePnP measured them
            m = self.markers[int(d.name.split('_')[1])]
            R, _ = cv2.Rodrigues(d.rvec)
            tag_t = d.tvec - R @ np.array([0.0, 0.0, -m['depth'] / 2])
            cv2.drawFrameAxes(frame_bgr, self.K, self.dist, d.rvec, tag_t, half, 2)
            x, y = d.corners[0].astype(int)
            label = f'{d.frame} z={d.tvec[2]:.2f}m err={d.reproj_err_px:.1f}px'
            cv2.putText(frame_bgr, label, (x, max(15, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return frame_bgr
