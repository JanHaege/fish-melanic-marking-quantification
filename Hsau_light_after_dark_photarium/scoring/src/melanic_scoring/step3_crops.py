import math

import cv2 as cv
import numpy as np

from .step2_keypoints import ANAL_END, DORSAL_END, DORSAL_FRONT, EYE, PEDUNCLE, PELVIC, WHOLE_FISH

FLANK = [DORSAL_FRONT, DORSAL_END, PEDUNCLE, ANAL_END, PELVIC]
FISH_LIMITS = dict(background=0.10, aspect=4.5, filled=(0.0, 1.0))
FLANK_LIMITS = dict(background=0.08, aspect=3.1, filled=(0.53, 0.68))


def axis_angle(peduncle, eye):
    dx, dy = eye[0] - peduncle[0], eye[1] - peduncle[1]
    if dx == 0:
        return 90 if dy < 0 else 270
    a = math.degrees(math.atan2(dy, dx))
    if dy == 0:
        return 0
    if dx < 0:
        return a + 180 if dy < 0 else a - 180
    return a - 360 if dy > 0 else a


def rotate(image, pts, a, height, margin):
    w = image.shape[1]
    m = cv.getRotationMatrix2D((w / 2, height / 2), a, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    cw, ch = int(height * sin + w * cos), int(height * cos + w * sin)
    m[0, 2] += cw / 2 - w / 2 + margin
    m[1, 2] += ch / 2 - height / 2 + margin
    r = np.radians(a)
    out = np.full(pts.shape, np.nan)
    for k in np.flatnonzero(np.isfinite(pts[:, 0])):
        dx, dy = pts[k, 0] - w / 2, pts[k, 1] - height / 2
        out[k] = (int(w / 2 + math.cos(r) * dx + math.sin(r) * dy + (cw - w) / 2) + margin,
                  int(height / 2 - math.sin(r) * dx + math.cos(r) * dy + (ch - height) / 2) + margin)
    return cv.warpAffine(image, m, (cw + 2 * margin, ch + 2 * margin)), out


def cut_polygon(image, polygon):
    mask = np.zeros_like(image)
    cv.fillPoly(mask, [polygon], 255)
    x, y, w, h = cv.boundingRect(polygon)
    return cv.bitwise_and(image, mask)[y:y + h, x:x + w], (x, y)


def problem(crop, limits):
    body = cv.morphologyEx((crop > 0).astype(np.uint8) * 255, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv.findContours(body, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "empty"
    contour = max(contours, key=cv.contourArea)
    mask = np.zeros_like(body)
    cv.drawContours(mask, [contour], -1, 255, -1)
    inside = mask > 0
    if inside.sum() < 100:
        return "empty"
    gradient = cv.magnitude(cv.Sobel(crop, cv.CV_32F, 1, 0, ksize=3), cv.Sobel(crop, cv.CV_32F, 0, 1, ksize=3))
    bright = crop >= np.percentile(crop[inside].astype(np.float32), 75)
    smooth = cv.blur(gradient, (9, 9)) <= np.percentile(gradient[inside], 35)
    background = cv.morphologyEx((inside & bright & smooth).astype(np.uint8), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv.connectedComponentsWithStats(background, 8)
    if n > 1 and stats[1:, cv.CC_STAT_AREA].max() / inside.sum() >= limits["background"]:
        return "background"
    w, h = cv.minAreaRect(contour)[1]
    if min(w, h) == 0 or max(w, h) / min(w, h) >= limits["aspect"]:
        return "aspect"
    if not limits["filled"][0] <= cv.contourArea(contour) / (w * h) <= limits["filled"][1]:
        return "outline"
    return ""


def make(gray, pts, box_height):
    missing = np.full((13, 2), np.nan)
    out = {name: (None, missing, "missing_keypoints") for name in ("fish", "flank")}
    found = np.isfinite(pts[:, 0])
    if not (found[EYE] and found[PEDUNCLE]):
        return out
    margin = gray.shape[0] - box_height
    if np.nanmax(pts[:, 1]) < box_height - 2:
        gray, margin = gray[:box_height], 0
    a = axis_angle(pts[PEDUNCLE], pts[EYE])
    if a != 0:
        gray, pts = rotate(gray, pts, a, box_height, margin)
    head_right = pts[EYE, 0] >= pts[PEDUNCLE, 0]
    for name, ids, limits in (("fish", WHOLE_FISH, FISH_LIMITS), ("flank", FLANK, FLANK_LIMITS)):
        if not found[ids].all():
            continue
        polygon = pts[ids].astype(np.float32)
        if name == "fish":
            polygon = cv.convexHull(polygon)
        crop, corner = cut_polygon(gray, polygon.astype(np.int32).reshape(-1, 1, 2))
        kp = pts - corner
        if head_right:
            crop, kp[:, 0] = cv.flip(crop, 1), crop.shape[1] - 1 - kp[:, 0]
        reason = problem(crop, limits)
        out[name] = (None, kp, f"qc_{reason}") if reason else (crop, kp, "regular")
    return out
