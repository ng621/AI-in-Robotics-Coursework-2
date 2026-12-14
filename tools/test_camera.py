#!/usr/bin/env python3
"""Check the USB camera opens at 640x480 and measure its frame rate (works on the Pi and in the container).

    python3 tools/test_camera.py
"""
import time

from calibrate_camera import find_camera, open_camera

device = find_camera()
cap = open_camera(device, 640, 480)
for _ in range(5):
    cap.read()  # let auto-exposure settle

frames, shape = 0, None
start = time.time()
while frames < 60 and time.time() - start < 10:
    ok, frame = cap.read()
    if ok:
        frames += 1
        shape = frame.shape
elapsed = time.time() - start
cap.release()

if frames == 0:
    print(f'camera FAIL: {device} opened but gave no frames')
else:
    print(f'camera OK: {device}  {shape}  {frames / elapsed:.1f} FPS')
