#!/usr/bin/env python3
"""Tape-measure calibration: focal length from flat-on chessboard views at measured distances.

Run on the Pi desktop (not in Docker):

    python3 tools/calibrate_tape.py --cols 9 --rows 6 --square 0.025

1. Hold the chessboard flat-on (square to the camera), near the middle of the image.
2. Measure the distance from the front of the lens to the board with a tape measure.
3. When the text turns green, press SPACE, then type that distance in metres in the terminal.
4. Repeat at 4-6 different distances (e.g. 0.6, 0.8, 1.0, 1.2 m), then press C to save.

Each view gives  f = (pixels between neighbouring corners) * distance / square size.
The median of all views is saved to config/calib.npz with the optical centre at the
image centre and zero distortion (small on this narrow lens, and far safer than a
badly fitted distortion model).
"""
import argparse
import glob
import math
import os

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAT_MAX = 0.04  # opposite board edges may differ by at most 4% in length to count as flat-on


def find_camera():
    # The by-id path stays the same even if the camera is re-plugged and gets a new /dev/videoN
    paths = sorted(glob.glob('/dev/v4l/by-id/*video-index0'))
    return paths[0] if paths else 0


def flatness(g):
    """Relative length difference of opposite outer edges of the board (0 = perfectly flat-on)."""
    tl, tr, bl, br = g[0, 0], g[0, -1], g[-1, 0], g[-1, -1]
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    return max(abs(top - bottom) / max(top, bottom), abs(left - right) / max(left, right))


def corner_spacing(g):
    """Average pixel distance between neighbouring corners, across and down the board."""
    step_x = np.linalg.norm(np.diff(g, axis=1), axis=2).mean()
    step_y = np.linalg.norm(np.diff(g, axis=0), axis=2).mean()
    return (step_x + step_y) / 2


def save(focals, w, h, out_path):
    f = float(np.median(focals))
    spread = 100 * (max(focals) - min(focals)) / f
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((5, 1))
    np.savez(out_path, K=K, dist=dist, width=w, height=h)
    print(f'\nfocal length f = {f:.1f} px from {len(focals)} views (spread {spread:.1f}%)')
    print(f'Horizontal field of view {math.degrees(2 * math.atan(w / (2 * f))):.1f} deg')
    print('K =\n', np.round(K, 1))
    if spread > 8:
        print('WARNING: views disagree by more than 8%: re-measure the distances and run again.')
    print('Saved', out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cols', type=int, default=9, help='inner corners along the long side')
    p.add_argument('--rows', type=int, default=6, help='inner corners along the short side')
    p.add_argument('--square', type=float, default=0.025, help='measured square size in metres')
    p.add_argument('--out', default=os.path.join(REPO, 'config', 'calib.npz'))
    args = p.parse_args()

    device = find_camera()
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open camera {device}. Is another program (or the container) using it?')
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'Camera {device} open at {w}x{h}')

    pattern = (args.cols, args.rows)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    focals = []

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        flat = False
        if found:
            cv2.drawChessboardCorners(view, pattern, corners, found)
            flat = flatness(corners.reshape(args.rows, args.cols, 2)) < FLAT_MAX
            text = 'FLAT - press SPACE' if flat else 'turn it square-on to the camera'
            cv2.putText(view, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if flat else (0, 200, 255), 2)
        cv2.putText(view, f'views {len(focals)}  SPACE=measure  C=save  Q=quit', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow('tape calibration', view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print('Quit without saving.')
            break
        if key == ord(' '):
            if not (found and flat):
                print('Board not found or not flat-on: not measured.')
                continue
            g = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit).reshape(args.rows, args.cols, 2)
            spacing = corner_spacing(g)
            try:
                distance = float(input('Tape distance lens -> board in metres (e.g. 0.80): '))
            except ValueError:
                print('Not a number: view skipped.')
                continue
            f = spacing * distance / args.square
            focals.append(f)
            print(f'  view {len(focals)}: {distance:.2f} m -> f = {f:.1f} px')
        if key == ord('c'):
            if len(focals) < 3:
                print(f'Measure at least 3 distances first (have {len(focals)}).')
                continue
            save(focals, w, h, args.out)
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
