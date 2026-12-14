#test_colour_detector.py - check the colour detector WITHOUT ROS.

#Live from the camera (needs a display):
#    python3 test_colour_detector.py --config ../config/colour_objects.yaml \
#        --calib ../config/calib.npz --device 0

#On saved images (no display needed, writes *_pose.jpg next to each image):
#    python3 test_colour_detector.py --config ../config/colour_objects.yaml \
#        --calib ../config/calib.npz img1.jpg img2.jpg

#Accuracy test for the slides: put an object at a measured distance (e.g. 0.50 m from
#the lens), run on a saved image and compare the printed z with the tape measure.
#Run it from the repo root or set PYTHONPATH so 'pde3802_pose' can be imported.

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pde3802_pose.colour_detector import ColourPoseDetector  # noqa: E402
from calibrate_camera import find_camera, open_camera  # noqa: E402  (same tools folder)


def report(dets):
    for d in dets:
        x, y, z = d.tvec
        print(f"  {d.frame:12s} x={x:+.3f} y={y:+.3f} z={z:.3f} m  "
              f"reproj={d.reproj_err_px:.2f}px")
    if not dets:
        print("  (nothing detected)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--device", default=None, help="camera path or index (default: auto)")
    ap.add_argument("images", nargs="*")
    args = ap.parse_args()

    det = ColourPoseDetector(args.config, args.calib)

    if args.images:
        det.alpha = 0  # no smoothing between unrelated images
        for path in args.images:
            img = cv2.imread(path)
            if img is None:
                print(f"{path}: cannot read")
                continue
            print(path)
            dets = det.detect(img)
            report(dets)
            out = os.path.splitext(path)[0] + "_pose.jpg"
            cv2.imwrite(out, det.draw(img, dets))
        return

    device = find_camera() if args.device is None else (int(args.device) if args.device.isdigit() else args.device)
    cap = open_camera(device, 640, 480)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera")
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = det.detect(frame)
        if n % 15 == 0:
            report(dets)
        n += 1
        cv2.imshow("colour pose (q to quit)", det.draw(frame, dets))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
