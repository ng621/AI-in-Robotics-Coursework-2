#!/usr/bin/env python3
"""Check the ArUco detector WITHOUT ROS (run on the Pi desktop, not in Docker).

    python3 tools/test_aruco_detector.py

Shows the camera with each tag's outline and axes, and prints its position
(x, y, z in metres) and rotation (roll, pitch, yaw in degrees) twice a second.
Press Q to quit.

Accuracy test for the slides: hold a tag square-on to the camera at 0.30, 0.50
and 0.80 m (measured from the lens to the tag) and compare z with the tape measure.
"""
import argparse
import os
import sys
import time

import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from calibrate_camera import find_camera, open_camera  # noqa: E402  (same tools folder)
from pde3802_pose import pose_utils as pu  # noqa: E402
from pde3802_pose.aruco_detector import ArucoPoseDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(REPO, 'config', 'aruco_objects.yaml'))
    ap.add_argument('--calib', default=os.path.join(REPO, 'config', 'calib.npz'))
    ap.add_argument('--device', default=None, help='camera path or index (default: auto)')
    args = ap.parse_args()

    det = ArucoPoseDetector(args.config, args.calib)
    device = find_camera() if args.device is None else (
        int(args.device) if args.device.isdigit() else args.device)
    cap = open_camera(device, 640, 480)

    last_print, frames, start = 0.0, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        dets = det.detect(frame)
        frames += 1

        now = time.time()
        if now - last_print > 0.5:
            last_print = now
            print(f'--- {frames / (now - start):.1f} FPS')
            for d in dets:
                x, y, z = d.tvec
                roll, pitch, yaw = pu.rvec_to_euler_deg(d.rvec)
                print(f'{d.frame:15s} x={x:+.3f} y={y:+.3f} z={z:.3f} m   '
                      f'roll={roll:+6.1f} pitch={pitch:+6.1f} yaw={yaw:+6.1f} deg   err={d.reproj_err_px:.2f}px')
            if not dets:
                print('(no tags detected)')

        cv2.imshow('ArUco pose (Q to quit)', det.draw(frame, dets))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
