"""Approx colour (median HSV of central 50% of bbox) and region label (zone or 3x3 grid)."""
import cv2, numpy as np
import os, yaml

_GRID = [["top-left", "top", "top-right"], ["left", "centre", "right"], ["bottom-left", "bottom", "bottom-right"]]


def named_colour(h, s, v):
    # NOTE: deliberately crude thresholds; reported as "approx colour"
    if v < 60: return "black"
    if s < 40: return "white" if v > 200 else ("silver" if v > 130 else "grey")
    if h < 12 or h >= 165: return "red"
    if h < 38: return "yellow"
    if h < 85: return "green"
    return "blue"


def dominant_colour(frame, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    x1, x2, y1, y2 = x1 + w // 4, x2 - w // 4, y1 + h // 4, y2 - h // 4
    H, W = frame.shape[:2]
    crop = frame[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return named_colour(*[float(np.median(hsv[:, i])) for i in range(3)])


def load_zones(path="config/zones.yaml"):
    return yaml.safe_load(open(path)) if os.path.exists(path) else None


def region_label(cx, cy, W, H, zones=None):
    if zones:  # polygons in normalised 0-1 coords
        for name, poly in zones.items():
            pts = (np.array(poly, dtype=np.float32) * [W, H]).astype(np.float32)
            if cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0:
                return name
    return _GRID[min(2, int(3 * cy / H))][min(2, int(3 * cx / W))]
