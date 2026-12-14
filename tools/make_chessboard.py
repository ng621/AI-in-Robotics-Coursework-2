#!/usr/bin/env python3
"""Make a printable chessboard: 10 x 7 squares = 9 x 6 inner corners, 25 mm squares on A4.

    python3 tools/make_chessboard.py

Print chessboard.png at 100% / "actual size", glue it flat on card, then measure
one square with a ruler and pass that size to calibrate_camera.py.
"""
import cv2
import numpy as np

DPI = 300
SQUARE_MM = 25
COLS, ROWS = 10, 7  # squares, not corners

px = int(round(SQUARE_MM / 25.4 * DPI))
page = np.full((int(210 / 25.4 * DPI), int(297 / 25.4 * DPI)), 255, np.uint8)  # A4 landscape
board = np.kron((np.indices((ROWS, COLS)).sum(axis=0) % 2) * 255, np.ones((px, px))).astype(np.uint8)
y0 = (page.shape[0] - board.shape[0]) // 2
x0 = (page.shape[1] - board.shape[1]) // 2
page[y0:y0 + board.shape[0], x0:x0 + board.shape[1]] = board
cv2.imwrite('chessboard.png', page)
print('Saved chessboard.png (print at 100% scale)')
