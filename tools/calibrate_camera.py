#!/usr/bin/env python3
"""Live chessboard calibration for the USB camera (run on the Pi, not in Docker).

The camera image is shown live. When the whole chessboard is found its corners
are drawn in colour. Press SPACE to keep that view, C to calibrate once you have
enough views, Q to quit without saving.

    python3 tools/calibrate_camera.py --cols 9 --rows 6 --square 0.025

Writes config/calib.npz (K, dist, width, height), which the pose node loads.
"""
import argparse
import glob
import math
import os

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_camera():
    # The by-id path stays the same even if the camera is re-plugged and gets a new /dev/videoN
    paths = sorted(glob.glob('/dev/v4l/by-id/*video-index0'))
    return paths[0] if paths else 0


def open_camera(device, width, height):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    # MJPG lets USB 2.0 cameras deliver 640x480 at full frame rate
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open camera {device}. Is another program (or the container) using it?')
    return cap


def calibrate(obj_pts, img_pts, size, out_path):
    w, h = size
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fov_x = math.degrees(2 * math.atan(w / (2 * fx)))

    print('\nK =\n', np.round(K, 2))
    print('dist =', np.round(dist.ravel(), 4))
    print(f'Horizontal field of view: {fov_x:.1f} deg')

    # Sanity checks: a good calibration passes all four
    checks = [
        (f'RMS error {rms:.3f} px (want < 1.0)', rms < 1.0),
        (f'cx = {cx:.1f} (want near {w / 2:.0f})', abs(cx - w / 2) < 0.15 * w),
        (f'cy = {cy:.1f} (want near {h / 2:.0f})', abs(cy - h / 2) < 0.15 * h),
        (f'fx = {fx:.1f}, fy = {fy:.1f} (want within 10% of each other)', abs(fx - fy) / fx < 0.10),
    ]
    for text, ok in checks:
        print(('PASS  ' if ok else 'FAIL  ') + text)

    np.savez(out_path, K=K, dist=dist, width=w, height=h)
    print('Saved', out_path)
    if not all(ok for _, ok in checks):
        print('Some checks failed: run again with more varied views.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cols', type=int, default=9, help='inner corners along the long side')
    p.add_argument('--rows', type=int, default=6, help='inner corners along the short side')
    p.add_argument('--square', type=float, default=0.025, help='measured square size in metres')
    p.add_argument('--device', default=None, help='camera path or index (default: auto)')
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--min-views', type=int, default=15)
    p.add_argument('--out', default=os.path.join(REPO, 'config', 'calib.npz'))
    args = p.parse_args()

    if args.device is None:
        device = find_camera()
    else:
        device = int(args.device) if args.device.isdigit() else args.device
    cap = open_camera(device, args.width, args.height)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'Camera {device} open at {w}x{h}')
    if (w, h) != (args.width, args.height):
        print(f'WARNING: asked for {args.width}x{args.height} but got {w}x{h}')

    pattern = (args.cols, args.rows)
    # 3D corner positions on the flat board (z = 0), in metres
    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    find_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK

    img_dir = os.path.expanduser('~/calib_images')
    os.makedirs(img_dir, exist_ok=True)
    obj_pts, img_pts = [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, find_flags)

        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, pattern, corners, found)
        colour = (0, 255, 0) if found else (0, 0, 255)
        cv2.putText(view, f'views {len(obj_pts)}/{args.min_views}  SPACE=save  C=calibrate  Q=quit',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        cv2.imshow('calibration', view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print('Quit without saving.')
            break
        if key == ord(' '):
            if not found:
                print('Board not fully visible: not saved.')
                continue
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            obj_pts.append(objp)
            img_pts.append(corners)
            cv2.imwrite(os.path.join(img_dir, f'calib_{len(obj_pts):02d}.jpg'), frame)
            print(f'Saved view {len(obj_pts)}')
        if key == ord('c'):
            if len(obj_pts) < args.min_views:
                print(f'Need at least {args.min_views} views, have {len(obj_pts)}.')
                continue
            calibrate(obj_pts, img_pts, (w, h), args.out)
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
