import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

KEYPOINTS = ["01_eye", "02_inner_corner_mouth", "03_operculum", "04_rostral_base_of_dorsal_fin", "05_forehead",
             "06_upper_lip", "07_lower_lip", "08_suboperculum_interopercle", "09_interopercle_caudal_end",
             "10_rostral_base_of_pelvic_fin_origin", "11_caudal_base_of_anal_fin", "12_peduncle",
             "13_caudal_base_of_dorsal_fin"]
EYE, MOUTH, OPERCULUM, DORSAL_FRONT, FOREHEAD, UPPER_LIP, LOWER_LIP, SUBOPERCULUM, INTEROPERCLE, PELVIC, ANAL_END, \
    PEDUNCLE, DORSAL_END = range(13)
HEAD = [MOUTH, FOREHEAD, UPPER_LIP, LOWER_LIP]
WHOLE_FISH = list(range(DORSAL_FRONT, DORSAL_END + 1))
NEED_HEAD_AND_TAIL = [EYE, FOREHEAD, UPPER_LIP, LOWER_LIP, PEDUNCLE]


class ShapeModel:
    def __init__(self, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.shape, self.weight = np.array(d["shape"]), np.array(d["weight"])

    def predict(self, k, pts, heading):
        ok = np.isfinite(pts[:, 0])
        if ok.sum() < 2:
            return None
        mirror = np.array([heading, 1.0])
        s, r, t = similarity(self.shape[ok] * mirror, pts[ok], self.weight[ok])
        return s * (r @ (self.shape[k] * mirror)) + t

    def fill(self, pts, length, min_heading):
        pts = pts.copy()
        filled = np.zeros(13, bool)
        head = heading(pts, length, min_heading)
        if head == 0:
            return pts, filled
        for k in [EYE] + [k for k in WHOLE_FISH if k != PEDUNCLE] + [PEDUNCLE]:
            ok = np.isfinite(pts[:, 0])
            if ok[k] or k in NEED_HEAD_AND_TAIL and on_a_line(pts[ok]):
                continue
            p = self.predict(k, pts, head)
            if p is not None:
                pts[k], filled[k] = p, True
        return pts, filled


def similarity(src, dst, w):
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd((b * w[:, None]).T @ a)
    sign = np.diag([1.0, -1.0 if np.linalg.det(u) * np.linalg.det(vt) < 0 else 1.0])
    r = u @ sign @ vt
    s = (d * np.diag(sign)).sum() / (w * (a ** 2).sum(1)).sum()
    return s, r, md - s * (r @ ms)


def heading(pts, length, min_heading):
    """1 = head left, -1 = head right, 0 = unclear."""
    def x_of(k, others):
        if np.isfinite(pts[k, 0]):
            return pts[k, 0]
        x = pts[others, 0][np.isfinite(pts[others, 0])]
        return x.mean() if x.size else np.nan
    dx = x_of(EYE, HEAD) - x_of(PEDUNCLE, [ANAL_END, DORSAL_END])
    if not abs(dx) >= min_heading * length:
        return 0
    return -1 if dx > 0 else 1


def on_a_line(p):
    if len(p) < 3:
        return False
    val, vec = np.linalg.eigh(np.cov((p - p.mean(0)).T))
    if 1 - val[0] / val[1] <= 0.95:
        return False
    tol = max(1.0, 0.05 * np.linalg.norm(p.max(0) - p.min(0)))
    return (np.abs((p - p.mean(0)) @ vec[:, 0]) <= tol).sum() > max(3, math.ceil(0.5 * len(p)))


LUCAS_KANADE = dict(winSize=(21, 21), maxLevel=3,
                    criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01))


def read_dlc(path, n_frames, width, height, min_likelihood):
    d = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    frames = [int(str(i).rsplit("_", 1)[-1].split(".")[0]) for i in d.index]
    fx, fy = width / int(width / 2), height / int(height / 2)
    out = np.full((n_frames, 13, 2), np.nan)
    for f, points in zip(frames, d.to_numpy(float).reshape(len(d), 13, 3)):
        for k, (x, y, likelihood) in enumerate(points):
            if likelihood >= min_likelihood:
                out[f, k] = round(x * fx), round(y * fy)
    return out


def fit(src, dst, use):
    best = None
    for mirror in (1, -1):
        s0 = src * [mirror, 1]
        ms, md = s0[use].mean(0), dst[use].mean(0)
        a, b = s0[use] - ms, dst[use] - md
        u, s, vt = np.linalg.svd(a.T @ b)
        d = np.diag([1, np.sign(np.linalg.det(u @ vt))])
        out = (s * np.diag(d)).sum() / (a ** 2).sum() * (s0 - ms) @ (u @ d @ vt) + md
        error = ((out[use] - dst[use]) ** 2).sum()
        if best is None or error < best[0]:
            best = error, out
    return best[1]


class RecordingShape:

    def __init__(self, pts, lit, c):
        frames = np.flatnonzero(np.isfinite(pts[:, :, 0]).all(1) & lit)
        if len(frames) < 20:
            raise RuntimeError("fewer than 20 lit frames with all 13 keypoints")
        every = np.ones(13, bool)
        shape = pts[frames[len(frames) // 2]]
        for _ in range(3):
            shape = np.median(np.stack([fit(pts[f], shape, every) for f in frames]), 0)
        self.shape, self.L, self.c = shape, float(np.hypot(*(shape[EYE] - shape[PEDUNCLE]))), c
        residual = np.array([np.hypot(*(fit(shape, pts[f], every) - pts[f]).T) / self.L for f in frames])
        clean = residual.max(1) <= c["clean_max"]
        self.movement = np.maximum(1.4826 * np.median(residual[clean] if clean.any() else residual, 0), 0.003)
        self.z = np.full(13, float(c["z"]))
        self.z[[OPERCULUM, SUBOPERCULUM, INTEROPERCLE]] = c["z_gill"]

    def implausible(self, p):
        """Keypoints that do not fit the shape, removed one at a time: the one whose removal lets the rest fit best.
        Returns (removed, kept mask, whether more than max_off were off)."""
        def worst(use):
            r = np.hypot(*(fit(self.shape, p, use) - p).T) / self.L
            return np.where(use & (r > self.c["min_off"]), r / self.movement / self.z, 0).max()
        use, off = np.isfinite(p[:, 0]), []
        while use.sum() >= 5 and worst(use) > 1:
            if len(off) >= self.c["max_off"]:
                return off, use, True
            rest = []
            for k in np.flatnonzero(use):
                without = use.copy()
                without[k] = False
                rest.append((worst(without), k))
            k = int(min(rest)[1])
            use[k] = False
            off.append(k)
        return off, use, False


def combine(m1, m2, own, model, agree):
    """Average of the two models, weighted by 1 / distance squared from the position expected from the other
    plausible points (shape model). More than agree x L apart: only the closer one. One model only: its point."""
    pts = np.where(np.isfinite(m1), m1, m2)
    source = np.where(np.isfinite(m1[:, :, 0]), 1, np.where(np.isfinite(m2[:, :, 0]), 2, 0))
    both = np.isfinite(m1[:, :, 0]) & np.isfinite(m2[:, :, 0])
    for f in np.flatnonzero(both.any(1)):
        first = pts[f].copy()
        plausible = own.implausible(first)[1]
        for k in np.flatnonzero(both[f]):
            a, b, share = m1[f, k], m2[f, k], 0.5
            others = plausible & (np.arange(13) != k)
            if others.sum() >= 5:
                expected = fit(model.shape, first, others)[k]
                off1, off2 = ((a - expected) ** 2).sum(), ((b - expected) ** 2).sum()
                if off1 + off2 > 0:
                    share = off1 / (off1 + off2)
            if np.hypot(*(a - b)) > agree * own.L:
                share = float(share > 0.5)
            pts[f, k] = a + share * (b - a)
            source[f, k] = 2 if share > 0.5 else 1
    return pts, source


def check_pelvic(pts, source, m1, m2, own, limit):
    k = PELVIC
    for f in np.flatnonzero(np.isfinite(pts[:, k, 0])):
        use = np.isfinite(pts[f, :, 0])
        use[k] = False
        if use.sum() < 5:
            continue
        expected = fit(own.shape, pts[f], use)[k]

        def distance(p):
            return np.hypot(*(p - expected))
        here = distance(pts[f, k])
        if here <= limit * own.L:
            continue
        others = {"model1": m1[f, k], "model2": m2[f, k]}
        others.pop(source[f, k], None)
        name = min(others, key=lambda m: np.nan_to_num(distance(others[m]), nan=np.inf))
        if distance(others[name]) < here:
            pts[f, k], source[f, k] = others[name], name


def drop_jumps(pts, limit, half=3):
    complete = np.flatnonzero(np.isfinite(pts[:, :, 0]).all(1))
    if len(complete) < 2 * half + 1:
        return pts
    body = np.full((len(complete), 13, 2), np.nan)
    for i, f in enumerate(complete):
        v = pts[f, PEDUNCLE] - pts[f, EYE]
        L = np.hypot(*v)
        c, s = v / L
        d = pts[f] - pts[f, EYE]
        body[i] = np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], 1) / L
    out = pts.copy()
    for i, f in enumerate(complete):
        median = np.median(body[max(0, i - half):i + half + 1], axis=0)
        out[f, np.hypot(*(body[i] - median).T) > limit] = np.nan
    return out


def flow_between(flow, a, b):
    v = flow[min(a, b) + 1:max(a, b) + 1]
    return float(v.sum()) if np.isfinite(v).all() else None


def fill_gaps(pts, flow, c, gray):
    """Missing keypoints of frames with at least one keypoint, from the nearest frame within max_frames: copied where
    the fish was still in between (summed flow < still_flow), else tracked (Lucas-Kanade). gray(f) = image of frame f.
    Returns points, method ("copy", "lk" or "") and distance in frames."""
    n, out = len(pts), pts.copy()
    method, distance = np.full(pts.shape[:2], "", dtype="<U10"), np.zeros(pts.shape[:2], int)
    found = np.isfinite(pts[:, :, 0])
    for f, k in gaps(pts):
        steps = [s * d for d in range(1, c["max_frames"] + 1) for s in (-1, 1) if 0 <= f + s * d < n]
        steps = [(d, flow_between(flow, f, f + d)) for d in steps if found[f + d, k]]
        steps = [(d, m) for d, m in steps if m is not None]
        near = next((d for d, m in steps if m < c["still_flow"]), None)
        if near is not None:
            out[f, k], method[f, k], distance[f, k] = pts[f + near, k], "copy", near
            continue
        for d, m in steps:
            p = track(gray, f + d, f, pts[f + d, k], c["track_max_error"]) if m < c["track_max_flow"] else None
            if p is not None:
                out[f, k], method[f, k], distance[f, k] = p, "lk", d
                break
    return out, method, distance


def gaps(pts):
    found = np.isfinite(pts[:, :, 0])
    return [(f, k) for f in np.flatnonzero(found.any(1)) for k in np.flatnonzero(~found[f])]


def track(gray, a, b, xy, max_error):
    step = 1 if b > a else -1
    pt = np.array([[xy]], np.float32)
    for f in range(a, b, step):
        image = gray(f + step)
        new, ok, error = cv.calcOpticalFlowPyrLK(gray(f), image, pt, None, **LUCAS_KANADE)
        if ok[0, 0] != 1 or error[0, 0] > max_error:
            return None
        x, y = new[0, 0]
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            return None
        pt = new
    return pt[0, 0]


def run(m1, m2, lit, flow, model, c, gray_frames):
    own = RecordingShape(m1, lit, c["plausible"])
    pts, source = combine(m1, m2, own, model, c["agree"])
    pts = drop_jumps(pts, c["max_jump"])
    reach = c["gaps"]["max_frames"]
    wanted = {g for f, _ in gaps(pts) for g in range(f - reach, f + reach + 1)}
    images = gray_frames(wanted) if wanted else {}
    found = np.isfinite(pts[:, :, 0])
    pts, method, distance = fill_gaps(pts, flow, c["gaps"], images.get)
    source = np.where(found, np.where(source == 1, "model1", "model2"), method).astype("<U10")
    with np.errstate(invalid="ignore"):
        length = float(np.nanmedian(np.hypot(*(pts[:, EYE] - pts[:, PEDUNCLE]).T)))
    present = np.flatnonzero(np.isfinite(pts[:, :, 0]).any(1))
    for f in present:
        pts[f], filled = model.fill(pts[f], length, c["min_heading"])
        source[f, filled] = "procrustes"
    check_pelvic(pts, source, m1, m2, own, c["pelvic_max_off"])
    implausible = np.full(len(pts), "", dtype="<U20")
    for f in present:
        off, _, many = own.implausible(pts[f])
        implausible[f] = "unfixable" if many else "+".join(KEYPOINTS[k][:2] for k in off)
    return pts, source, distance, implausible
