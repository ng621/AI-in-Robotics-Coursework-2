#hsv_tuner.py - find the HSV range for one coloured object, live from the Pi camera.
#Run on the Pi desktop (needs a display), with the object in front of the camera:
#    python3 hsv_tuner.py --device 0

#Move the sliders until ONLY the object is white in the "mask" window.
#Press  p  to print the range in the YAML format used by config/colour_objects.yaml
#Press  s  to save the current frame + mask 
#Press  q  to quit

import argparse
import time

import cv2
import numpy as np

from calibrate_camera import find_camera, open_camera  # same tools folder: finds the USB camera by its fixed name

WIN = "controls"


def nothing(_):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None, help="camera path or index (default: auto)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    device = find_camera() if args.device is None else (int(args.device) if args.device.isdigit() else args.device)
    cap = open_camera(device, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.device}. Check ls /dev/video* "
                         "and stop anything else using the camera.")

    cv2.namedWindow(WIN)
    for name, start, maxv in [("H low", 0, 179), ("S low", 100, 255), ("V low", 60, 255),
                              ("H high", 179, 179), ("S high", 255, 255), ("V high", 255, 255)]:
        cv2.createTrackbar(name, WIN, start, maxv, nothing)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        lo = np.array([cv2.getTrackbarPos(n, WIN) for n in ("H low", "S low", "V low")])
        hi = np.array([cv2.getTrackbarPos(n, WIN) for n in ("H high", "S high", "V high")])
        mask = cv2.inRange(hsv, lo, hi)
        cv2.imshow("camera", frame)
        cv2.imshow("mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            print(f"      - [{lo[0]}, {lo[1]}, {lo[2]}, {hi[0]}, {hi[1]}, {hi[2]}]")
        if key == ord("s"):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"tuner_{stamp}_frame.jpg", frame)
            cv2.imwrite(f"tuner_{stamp}_mask.jpg", mask)
            print(f"Saved tuner_{stamp}_*.jpg")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
