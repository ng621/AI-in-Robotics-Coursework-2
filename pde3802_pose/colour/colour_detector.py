#!/usr/bin/env python3
"""
1. Convert the frame to HSV and threshold it with each object's colour range(s).
2. Clean the mask with morphology, then take the largest contour.
3. Fit a 4-corner polygon to the contour (falls back to a rotated rectangle).
4. Order the 4 corners consistently (top-left, top-right, bottom-right, bottom-left),
   making sure the LONGER image edge is matched to the LONGER real edge.
5. solvePnP (IPPE, for planar targets) with the measured face size gives the pose of
   the face centre relative to the camera. Optionally shift it back by half the box
   depth so the TF frame sits at the centre of the box.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np
import yaml


@dataclass
class Detection:
    # One detected object and its pose in the camera frame.
    name: str            # key in the YAML file
    frame: str           #TF frame name to publish
    tvec: np.ndarray     # (3,) translation in metres, camera frame
    rvec: np.ndarray     #(3,) Rodrigues rotation vector, camera frame
    quat: tuple          #(x, y, z, w) quaternion, ready for a TransformStamped
    corners: np.ndarray  #(4, 2) image corners used for PnP (TL, TR, BR, BL)
    reproj_err_px: float # mean re-projection error of the 4 corners


def rvec_to_quat(rvec):
    #Rodrigues vector --> quaternion (x, y, z, w).
    R, _ = cv2.Rodrigues(rvec)
    # Standard rotation-matrix-to-quaternion conversion (numerically stable branch choice)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (x, y, z, w)


def order_corners(pts):
    #Order 4 image points as TL, TR, BR, BL.
    #Sort by angle around the centroid (clockwise in image coordinates, since y points down),
    # then rotate the list so the point with the smallest x+y (top-left) comes first.
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                 # clockwise on screen
    start = int(np.argmin(pts.sum(axis=1)))    # top-left
    return np.roll(pts, -start, axis=0)


class ColourPoseDetector:
    def __init__(self, config_path, calib_path=None):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        cam = cfg.get("camera", {})
        calib_path = calib_path or cam.get("calib_file", "calib.npz")
        calib = np.load(calib_path)
        self.K = calib["K"].astype(np.float64)
        self.dist = calib["dist"].astype(np.float64)

        det = cfg.get("detection", {})
        self.min_area = det.get("min_area_px", 1500)
        self.min_fill = det.get("min_fill_ratio", 0.75)
        self.blur_k = det.get("blur_ksize", 5)
        self.morph_k = det.get("morph_ksize", 5)
        self.alpha = det.get("smoothing_alpha", 0.5)
        self.aspect_tol = det.get("aspect_tolerance", 0.4)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.morph_k, self.morph_k))

        self.objects = {}
        for name, o in cfg["objects"].items():
            w, h = float(o["face_w_m"]), float(o["face_h_m"])
            if h > w:  # always keep w as the long edge
                w, h = h, w
            # 3D model of the visible face, centred on the face, in TL, TR, BR, BL order
            model = np.array([[-w / 2, -h / 2, 0.0],
                              [ w / 2, -h / 2, 0.0],
                              [ w / 2,  h / 2, 0.0],
                              [-w / 2,  h / 2, 0.0]], dtype=np.float64)
            self.objects[name] = {
                "frame": o.get("frame", name),
                "w": w, "h": h,
                "depth": float(o.get("depth_m", 0.0)),
                "ranges": [np.array(r, dtype=np.int32) for r in o["hsv"]],
                "model": model,
            }
        self._prev = {}  # smoothed tvec per object

        #masks
    def mask_for(self, hsv, name):
        """Binary mask of one object's colour (union of all its HSV ranges)."""
        mask = None
        for r in self.objects[name]["ranges"]:
            m = cv2.inRange(hsv, r[:3], r[3:])
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        return mask

    # corners
    def find_corners(self, mask, expected_aspect=None):
        
        #Largest valid quadrilateral in the mask --> 4 ordered corners, or None.
        #A blob is valid if it is big enough, box-like (fills its fitted rectangle) and,
        #when expected_aspect is given, has roughly the object's long/short edge ratio.
        #The aspect check stops e.g. a square ArUco tag being taken for a dark box.
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                return None  # contours are sorted, so all the rest are smaller
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw <= 0 or rh <= 0 or area / (rw * rh) < self.min_fill:
                continue  # not box-like (a hand, a shadow)
            if expected_aspect is not None:
                aspect = max(rw, rh) / min(rw, rh)
                if abs(aspect - expected_aspect) / expected_aspect > self.aspect_tol:
                    continue  # wrong shape for this object
            return self._corners_of(cnt, rect)
        return None

    def _corners_of(self, cnt, rect):
        # 04 ordered corners of a contour that has already passed the checks.

        # Prefer a true 4-corner polygon: it follows perspective (a trapezoid when tilted),
        # which a rotated rectangle cannot. Fall back to the rectangle if that fails.
        peri = cv2.arcLength(cnt, True)
        quad = None
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2)
                break
        if quad is None:
            quad = cv2.boxPoints(rect)
        return order_corners(quad)

    # pose
    def solve_pose(self, name, corners):
        obj = self.objects[name]
        # Match the long image edge to the long real edge: if the top edge is shorter
        # than the right edge, the box is turned ~90 deg in the image, so shift by one.
        top = np.linalg.norm(corners[1] - corners[0])
        right = np.linalg.norm(corners[2] - corners[1])
        if top < right:
            corners = np.roll(corners, -1, axis=0)

        ok, rvec, tvec = cv2.solvePnP(obj["model"], corners.astype(np.float64),
                                      self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = rvec.reshape(3), tvec.reshape(3)

        proj, _ = cv2.projectPoints(obj["model"], rvec, tvec, self.K, self.dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - corners, axis=1)))

        # Move from the front-face centre to the box centre 
        if obj["depth"] > 0:
            R, _ = cv2.Rodrigues(rvec)
            tvec = tvec + R @ np.array([0.0, 0.0, obj["depth"] / 2])

        # Exponential smoothing of position to reduce jitter in RViz
        if self.alpha > 0 and name in self._prev:
            tvec = self.alpha * self._prev[name] + (1 - self.alpha) * tvec
        self._prev[name] = tvec

        return Detection(name, obj["frame"], tvec, rvec, rvec_to_quat(rvec), corners, err)

    # public
    def detect(self, frame_bgr):
        #Run all objects on one BGR frame. Returns a list of Detection.
        blurred = cv2.GaussianBlur(frame_bgr, (self.blur_k, self.blur_k), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        out = []
        for name in self.objects:
            o = self.objects[name]
            aspect = o["w"] / o["h"] if self.aspect_tol > 0 else None
            corners = self.find_corners(self.mask_for(hsv, name), aspect)
            if corners is None:
                self._prev.pop(name, None)  # reset smoothing when the object is lost
                continue
            d = self.solve_pose(name, corners)
            if d is not None:
                out.append(d)
        return out

    def draw(self, frame_bgr, detections):
        #Draw outline, axes and distance for each detection.
        for d in detections:
            obj = self.objects[d.name]
            cv2.polylines(frame_bgr, [d.corners.astype(np.int32)], True, (0, 255, 255), 2)
            # Axes are drawn at the face centre (where PnP solved), length = half the short edge
            R, _ = cv2.Rodrigues(d.rvec)
            face_t = d.tvec - R @ np.array([0.0, 0.0, obj["depth"] / 2])
            cv2.drawFrameAxes(frame_bgr, self.K, self.dist, d.rvec, face_t, obj["h"] / 2, 2)
            x, y = d.corners[0].astype(int)
            label = f"{d.frame} z={d.tvec[2]:.2f}m err={d.reproj_err_px:.1f}px"
            cv2.putText(frame_bgr, label, (x, max(15, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        return frame_bgr
