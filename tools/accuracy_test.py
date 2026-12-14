#!/usr/bin/env python3
"""Accuracy and robustness test for the results slide (run on the Pi, not in Docker).

Place the objects square-on at a distance measured with a tape measure, from the lens
to the FRONT face of each object, then run:

    python3 tools/accuracy_test.py --distance 0.50 --label "desk, room light"

It grabs 30 frames, runs both detectors, and for every object prints:
    detection rate   share of frames in which the object was found (robustness)
    mean z           average distance to the front face (compare with the tape)
    error            mean z minus tape distance
    jitter           standard deviation of z (how steady the pose is)
Each run is appended to results/accuracy.csv, ready to paste into a table.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from calibrate_camera import find_camera, open_camera  # noqa: E402  (same tools folder)
from pde3802_pose.aruco_detector import ArucoPoseDetector  # noqa: E402
from pde3802_pose.colour_detector import ColourPoseDetector  # noqa: E402


def face_z(d, depth, towards_camera):
    """Distance to the object's front face: undo the move from the face to the object centre."""
    R, _ = cv2.Rodrigues(np.asarray(d.rvec, dtype=np.float64))
    # ArUco frames point z towards the camera, colour frames point z away from it
    offset = R @ np.array([0.0, 0.0, (-depth if towards_camera else depth) / 2])
    return float((d.tvec - offset)[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--distance', type=float, required=True, help='tape measure, lens to front face, metres')
    ap.add_argument('--label', default='', help='conditions, e.g. "white paper, window light"')
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--csv', default=os.path.join(REPO, 'results', 'accuracy.csv'))
    args = ap.parse_args()

    calib = os.path.join(REPO, 'config', 'calib.npz')
    aruco = ArucoPoseDetector(os.path.join(REPO, 'config', 'aruco_objects.yaml'), calib)
    colour = ColourPoseDetector(os.path.join(REPO, 'config', 'colour_objects.yaml'), calib)
    depth = {m['frame']: (m['depth'], True) for m in aruco.markers.values()}
    depth.update({o['frame']: (o['depth'], False) for o in colour.objects.values()})

    cap = open_camera(find_camera(), 640, 480)
    for _ in range(10):
        cap.read()  # let auto-exposure settle

    zs = {name: [] for name in depth}
    got = 0
    while got < args.frames:
        ok, frame = cap.read()
        if not ok:
            continue
        got += 1
        for d in aruco.detect(frame) + colour.detect(frame):
            dep, towards = depth[d.frame]
            zs[d.frame].append(face_z(d, dep, towards))
    cap.release()

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    new_file = not os.path.exists(args.csv)
    stamp = time.strftime('%Y-%m-%d %H:%M')
    print(f'\nTape distance {args.distance:.3f} m   {args.label}')
    print(f'{"object":15s} {"detected":>9s} {"mean z":>8s} {"error":>8s} {"jitter":>8s}')
    with open(args.csv, 'a', newline='') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(['time', 'conditions', 'object', 'tape_m', 'detection_rate',
                        'mean_z_m', 'error_cm', 'jitter_mm'])
        for name, values in zs.items():
            rate = len(values) / args.frames
            if values:
                mean = float(np.mean(values))
                err_cm = (mean - args.distance) * 100
                jitter_mm = float(np.std(values)) * 1000
                print(f'{name:15s} {rate:9.0%} {mean:8.3f} {err_cm:+7.1f}cm {jitter_mm:6.1f}mm')
                w.writerow([stamp, args.label, name, args.distance, f'{rate:.2f}',
                            f'{mean:.3f}', f'{err_cm:+.1f}', f'{jitter_mm:.1f}'])
            else:
                print(f'{name:15s} {rate:9.0%}        -        -        -')
                w.writerow([stamp, args.label, name, args.distance, '0.00', '', '', ''])
    print(f'Appended to {args.csv}')


if __name__ == '__main__':
    main()
