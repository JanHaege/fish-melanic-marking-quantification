import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from . import step4_stripe_position as ST
from .step2_keypoints import ANAL_END, DORSAL_END, DORSAL_FRONT, PEDUNCLE, PELVIC

GEOMETRY = json.loads(Path(__file__).with_name("flank_geometry.json").read_text(encoding="utf-8"))
ROWS = ("c-1_r-1", "c-1_r-2", "c-1_r-3")
BAR_FIELDS = {"anterior_5_bar": ("bar_12", "inter_6", "bar_11"), "anterior_3_bar": ("bar_10", "inter_5", "bar_9"),
              "anterior_1_bar": ("bar_8", "inter_4", "bar_7"), "center_bar": ("bar_6", "inter_3", "bar_5"),
              "posterior_1_bar": ("bar_14", "inter_7", "bar_13"), "posterior_3_bar": ("bar_16", "inter_8", "bar_15")}
GAP_FIELDS = {"anterior_6_no_bar": ("no_marking_12", "stripe_6", "no_marking_11"),
              "anterior_4_no_bar": ("no_marking_10", "stripe_5", "no_marking_9"),
              "anterior_2_no_bar": ("no_marking_8", "stripe_4", "no_marking_7"),
              "center_anterior": ("no_marking_6", "stripe_3", "no_marking_5"),
              "center_posterior": ("no_marking_4", "stripe_2", "no_marking_3"),
              "posterior_2_no_bar": ("no_marking_14", "stripe_7", "no_marking_13"),
              "posterior_4_no_bar": ("no_marking_16", "stripe_8", "no_marking_15")}
N_BARS = {"anterior": 3, "posterior": 2}


@dataclass
class Body:
    """Per column: top and bottom edge, depth, limits of the stripe (envelope), expected stripe line and thickness."""
    top: np.ndarray
    bottom: np.ndarray
    x0: int
    x1: int

    def __post_init__(self):
        self.D, self.L, n = self.bottom - self.top, max(self.x1 - self.x0, 1), len(self.top)
        e, position = GEOMETRY["stripe_envelope"], (np.arange(n) - self.x0) / self.L
        self.stripe_min = self.top + (np.interp(position, e["t"], e["upper"]) - 0.04) * self.D
        self.stripe_max = self.top + (np.interp(position, e["t"], e["lower"]) + 0.04) * self.D
        self.middle = (self.stripe_min + self.stripe_max) / 2
        t = GEOMETRY["stripe_thickness"]["per_tenth"]
        self.thickness = np.interp(np.clip(position, 0, 0.999), (np.arange(len(t)) + 0.5) / len(t), t) * self.D


def body_of(img):
    inside = img > 5
    columns = inside.any(0)
    top, bottom = edge_lines(inside)
    ok = columns & (bottom > top)
    x = np.flatnonzero(ok)
    return Body(np.where(columns, top, np.nan), np.where(columns, bottom, np.nan), x.min(), x.max())


def edge_lines(inside):
    contours, _ = cv.findContours(inside.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv.contourArea)
    p = cv.approxPolyDP(c, 0.01 * cv.arcLength(c, True), True).reshape(-1, 2).astype(float)
    n, tip = len(p), int(np.argmax(p[:, 0]))
    front = sorted(np.argsort(p[:, 0])[:2], key=lambda i: p[i, 1])
    xs = np.arange(inside.shape[1], dtype=float)

    def line(start, other):
        step = 1
        i = start
        while i != tip:
            i = (i + step) % n
            if i == other:
                step, i = -1, start
        a, b = p[start], p[(start + step) % n]
        return a[1] + (b[1] - a[1]) * (xs - a[0]) / (b[0] - a[0])
    return line(front[0], front[1]), line(front[1], front[0])


def expected_stripe(body, kp):
    """Middle of the envelope at the front; towards the back (50-80 % of L) the line through the keypoints: from
    between the fin origins to between the fin ends, then to the peduncle."""
    front = kp[DORSAL_FRONT] + 0.41 * (kp[PELVIC] - kp[DORSAL_FRONT])
    back = (kp[DORSAL_END] + kp[ANAL_END]) / 2
    xs = np.arange(len(body.top))
    line = front[1] + (xs - front[0]) / (back[0] - front[0]) * (back[1] - front[1])
    end = kp[PEDUNCLE]
    if end[0] > back[0] + 1:
        behind = xs > back[0]
        line[behind] = back[1] + (xs[behind] - back[0]) / (end[0] - back[0]) * (end[1] - back[1])
    w = np.clip(((xs - body.x0) / (body.x1 - body.x0) - 0.5) / 0.3, 0, 1)
    return (1 - w) * body.middle + w * line


def stripe_line(img, body, kp, c):
    """Middle of the stripe per column and how it was found: "template" (its row runs along the body), "dark_row"
    (another dark row along the body, close to the expected line), or "expected" (the expected line)."""
    expected = expected_stripe(body, kp)
    r = ST.rectify(img, body, c["trend"])
    found = ST.find_stripe(r, body, GEOMETRY["bar_spacing"], c["lower_ratio"], c["reach"])
    x = (body.x0 + body.x1) // 2
    if found:
        t, line = found
        x = int(np.clip(round(t["x"]), 0, len(line) - 1))
    if found and ST.contrast_along_body(r, body, t["row"], t["height"]) >= c["min_contrast"]:
        source, ok = "template", np.isfinite(line)
        shift = np.interp(np.arange(len(line)), np.flatnonzero(ok), (line - expected)[ok])
    else:
        row = (expected[x] - body.top[x]) / body.D[x]
        rows = ST.dark_rows_along_body(r, body)
        near = min(rows, key=lambda v: abs(v - row)) if rows else np.inf
        source = "dark_row" if abs(near - row) <= c["max_distance"] else "expected"
        shift = (near - row) * body.D if source == "dark_row" else 0 * body.D
    line = np.clip(expected + shift, body.top + body.thickness / 2, body.bottom - body.thickness / 2)
    line[:body.x0] = line[body.x1 + 1:] = np.nan
    return line, source


def field_size(img):
    H, W = img.shape
    # px; might need to be adjusted for another setup
    s = max(21 * round(int(H / 2) / 21), 105)
    while s >= 105:
        x0, y0, x1, y1 = box_at(int(W / 2), int(H / 2), s, s)
        if not (img[y0:y1, x0:x1] == 0).any():
            break
        s -= 21
    return s


def place_fields(img, body, kp, height, c):
    """Bar fields on the visible bars, searched outwards from the middle of the crop, one bar spacing at a time, and gap
    fields between them. Returns {name: (center x, width)} for both."""
    W, width, spacing = img.shape[1], height / 3, GEOMETRY["bar_spacing"] * body.L
    fins_end = (kp[ANAL_END, 0] + kp[DORSAL_END, 0]) / 2
    distance = np.abs(np.arange(img.shape[0])[:, None] - body.middle[None, :])
    in_rows = (distance >= height / 6) & (distance <= height / 2) & (img > 0)
    with np.errstate(all="ignore"):
        level = np.nanmedian(np.where(in_rows, img.astype(float), np.nan), axis=0)

    def mean(x, w=width / 3):
        a, b = max(int(round(x - w / 2)), 0), min(int(round(x + w / 2)), W)
        with np.errstate(all="ignore"):
            return float(np.nanmean(level[a:b])) if b > a else np.nan

    def skin(x, sp, paler):
        sides = np.array([mean(x - sp / 2), mean(x + sp / 2)])
        with np.errstate(all="ignore"):
            return np.nanmax(sides) if paler else np.nanmean(sides)

    def darkest_here(x):
        return all(mean(x) <= mean(x + d) for d in (-width / 6, width / 6))

    def middle_of_bar(x, ref):
        limit = ref - (ref - mean(x, 3)) * 0.5
        a = b = int(np.clip(round(x), 0, W - 1))
        while a > 0 and level[a - 1] < limit and x - a < 1.5 * width:
            a -= 1
        while b < W - 1 and level[b + 1] < limit and b - x < 1.5 * width:
            b += 1
        return (a + b) / 2

    def find_bar(x, sp, last=None):
        dark = [v for v in range(math.floor(x - spacing / 2), int(x + spacing / 2) + 1)
                if darkest_here(v) and (last is None or abs(v - last) >= width)]
        for paler in (False, True) if last is not None else (False,):
            visible = [v for v in dark if skin(v, sp, paler) - mean(v) >= c["min_bar_contrast"]]
            if visible:
                v = min(visible, key=lambda q: abs(q - x))
                return middle_of_bar(v, skin(v, sp, paler))
        return None

    middle = find_bar(W / 2, spacing)
    bars, gaps = {"center_bar": (float(W / 2) if middle is None else middle, width)}, {}
    for side, d in (("anterior", -1), ("posterior", 1)):
        last, sp, names = bars["center_bar"][0], spacing, ["center_" + side]
        for i in range(N_BARS[side]):
            x = last + d * sp
            if d > 0 and x - spacing / 2 > fins_end:
                break
            bar = find_bar(x, sp, last)
            if bar is not None and abs(bar - last) >= width:
                x, sp = bar, float(np.clip(abs(bar - last), 0.7 * spacing, 1.4 * spacing))
            if d > 0 and x > fins_end:
                break
            bars[f"{side}_{2 * i + 1}_bar"] = (x, width)
            last = x
        last = bars["center_bar"][0]
        for i in range(N_BARS[side] + 1):
            name = f"{side}_{2 * i}_no_bar" if i else "center_" + side
            following = bars.get(f"{side}_{2 * i + 1}_bar")
            inner = last + d * width / 2
            outer = following[0] - d * width / 2 if following else last + d * (spacing - width / 2)
            if d > 0 and not following:
                outer = min(outer, fins_end)
            gaps[name] = palest_place(*sorted((inner, outer)), body.L, mean, c)
            if not following:
                break
            last = following[0]
    return bars, gaps


def palest_place(a, b, L, mean, c):
    room = (b - a) * (1 - c["gap_margin"])
    w = min(room, c["gap_width"][1] * L)
    if w < c["gap_width"][0] * L:
        return (a + b) / 2, c["gap_width"][0] * L
    margin = (b - a) * c["gap_margin"] / 2
    first, last = a + margin + w / 2, b - margin - w / 2
    if last > first:
        return float(max(np.arange(first, last + 1), key=lambda x: np.nan_to_num(mean(x, w), nan=-1))), w
    return (a + b) / 2, w


def box_at(x, y, w, h):
    x, y, w, h = round(x), round(y), int(w), int(h)
    return int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)


def scaled(x, y, w, h, f):
    w2, h2 = round(round(w / 2) * f), round(round(h / 2) * f)
    return int(x - w2), int(y - h2), int(x + w2), int(y + h2)


def cut(a, box):
    x0, y0, x1, y1 = box
    return a[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]


def rescale(v):
    v = np.asarray(v)
    lo, hi = v.min(0), v.max(0)
    return (v - lo) / np.where(hi > lo, hi - lo, 1).astype(v.dtype)


def grow(img, allowed, box, center, dark):
    x0, y0, x1, y1 = box
    boxes, scores = [], []
    for f in (1, 1.1, 1.2, 1.3, 1.4, 1.5):
        b = box if f == 1 else scaled(*center, x1 - x0, y1 - y0, f)
        if b[0] < 0 or b[1] < 0 or b[2] > img.shape[1] or b[3] > img.shape[0] or not cut(allowed, b).all():
            continue
        v = cut(img, b)
        boxes.append(b)
        scores.append((float(np.std(v)), 1 - f, float(np.average(v)) if dark else 255 - float(np.average(v))))
    if not boxes:
        return box
    return boxes[int(np.argmin([float(sum(row)) for row in rescale(scores)]))]


def grid_cell(W, H, row):
    gap, side = H // 16, int(W / 6)
    h, w = gap * 4 + (H - 16 * gap) // 2, side * 4 + (W - 6 * side) // 3
    x0, y0 = side, (row + 1) * gap + row * h
    x, y = int(x0 + w / 2), int(y0 + h / 2)
    return x, y, w, h


def search_dark(img, allowed, kind, row, darkness):
    """Half-size box moved over its third of the field to the darkest and most uniform place, then grown. The box in the
    middle of the cell where the search area does not fit into the field."""
    H, W = img.shape
    cell = scaled(*grid_cell(W, H, row), 0.5)
    w, h = cell[2] - cell[0], cell[3] - cell[1]
    third = int(H / 3)
    fx, fy = int((W - w) / 3), int((third - h) / 3)
    x0, y0, size = fx - 5, row * third + fy - 5, third - h - fy
    if kind == "inter":
        x0, y0, size = x0 + int(fx / 4), y0 + int(fy / 4), int(fx / 2) + int(fx / 4)
    if not (x0 > 0 and y0 > 0):
        x0, y0 = x0 + 5, y0 + 5
    if x0 < 0 or y0 < 0 or y0 + size + h > H or x0 + size + w > W:
        return cell
    v = np.lib.stride_tricks.sliding_window_view(img[y0:y0 + size + h, x0:x0 + size + w], (h, w)).astype(np.float32)
    ok = np.lib.stride_tricks.sliding_window_view(allowed[y0:y0 + size + h, x0:x0 + size + w], (h, w)).all((-2, -1))
    if not ok.any():
        return cell
    score = np.full(ok.shape, np.inf)
    score[ok] = rescale(v.std((-2, -1))[ok]) + rescale(v.mean((-2, -1))[ok]) * darkness
    dy, dx = np.unravel_index(np.argmin(score), score.shape)
    x0, y0 = int(x0 + dx), int(y0 + dy)
    box = x0, y0, x0 + w, y0 + h
    return grow(img, allowed, box, (x0 + w // 2, y0 + h // 2), dark=True)


def slide_below(img, free, box, limit, darkness):
    """An upper bar box that lies above the limit: moved down onto it, at the darkest and most uniform columns of its
    cell; straight down if it fits nowhere."""
    H, W = img.shape
    w, h = box[2] - box[0], box[3] - box[1]
    x, _, cell_w, _ = grid_cell(W, H, 0)
    found = []
    for x0 in range(max(int(x - cell_w / 2), 0), min(int(x + cell_w / 2), W) - w + 1):
        y0 = max(int(np.ceil(np.nanmax(limit[x0:x0 + w]))), 0)
        b = x0, y0, x0 + w, y0 + h
        if y0 + h <= H and cut(free, b).all():
            v = cut(img, b).astype(np.float32)
            found.append((float(v.std()), float(v.mean()), b))
    if not found:
        xc = (box[0] + box[2]) // 2
        return box_at(xc, int(np.ceil(limit[xc])) + h / 2, w, h)
    std, mean, boxes = zip(*found)
    return boxes[int(np.argmin(rescale(std) + rescale(mean) * darkness))]


class Frame:

    def __init__(self, img, body, line, height, c):
        self.img, self.body, self.line, self.height, self.c = img, body, line, height, c
        self.taken = np.zeros(img.shape, bool)
        self.boxes, self.unscored = [], {}
        edge = c["dorsal_margin"] * body.D
        shift = np.nan_to_num(line - body.middle)
        self.dorsal_limit, self.ventral_limit = body.top + edge, body.bottom - edge
        self.shifted_limit = self.dorsal_limit + shift

    def skip(self, roi, reason):
        self.unscored[roi] = reason

    def add(self, roi, kind, field, row, box):
        self.taken[box[1]:box[3], box[0]:box[2]] = True
        self.boxes.append(dict(roi=roi, type=kind, field=field, grid=ROWS[row], box=box))

    def field_box(self, x, w):
        column, H, b = int(np.clip(round(x), 0, len(self.line) - 1)), self.height, self.body
        y = self.line[column] if np.isfinite(self.line[column]) else b.middle[column]
        if not np.isfinite(y):
            return None, "field_without_stripe_line"
        x0, y0, x1, y1 = (int(round(v)) for v in (x - w / 2, y - H / 2, x + w / 2, y + H / 2))
        if x0 < b.x0 or x1 > b.x1:
            return None, "field_past_body_end"
        if y0 < 0 or y1 > self.img.shape[0]:
            return None, "field_past_crop_edge"
        x0, y0, x1, y1 = box_at(x, (y0 + y1) / 2, w, H)
        if x0 < 0 or y0 < 0:
            return None, "field_past_crop_edge"
        return (x0, y0, min(x1, self.img.shape[1]), min(y1, self.img.shape[0])), ""

    def markings(self, field, names, box):
        x0, y0, x1, y1 = box
        img, free = cut(self.img, box), ~cut(self.taken, box)
        ok = (img > 0) & (img < 255)
        columns, rows = np.arange(x0, x1), np.arange(y0, y1)[:, None]
        half = self.body.thickness[columns] / 2 + self.c["stripe_margins"][0] * self.body.D[columns]
        stripe = np.abs(rows - self.line[columns]) <= half
        found = []
        for row, roi in enumerate(names):
            kind = roi.split("_")[0]
            if kind == "no":
                continue
            allowed = ok & free & ~(stripe & (kind == "bar"))
            limit = self.dorsal_limit[columns] - y0
            if kind == "bar" and row == 0:
                allowed = allowed & (np.arange(len(img))[:, None] >= limit)
            b = search_dark(img, allowed, kind, row, self.c["darkness_weight"])
            if kind == "bar" and row == 0 and b[1] < limit[(b[0] + b[2]) // 2] - 0.5:
                b = slide_below(img, free & (img > 0), b, limit, self.c["darkness_weight"])
            if not cut(free, b).all():
                self.skip(roi, "occupied")
            elif (cut(img, b) == 0).any():
                self.skip(roi, "off_body")
            else:
                free[b[1]:b[3], b[0]:b[2]] = False
                found.append((roi, kind, row, (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)))
        for roi, kind, row, b in found:
            if kind == "bar":
                b, why = self.off_stripe(b, row)
                if b is None:
                    self.skip(roi, why)
                    continue
            self.add(roi, kind, field, row, b)

    def off_stripe(self, box, row):
        """The bar box moved, and shortened if needed, to lie between the dorsal (ventral) limit, or the body's edge where
        that comes first, and the stripe zone, with the first stripe margin that leaves min_box_height. Returns the box, or
        None and why it is not scored: no_room if no margin leaves that height, off_body if it reaches outside the body."""
        x0, y0, x1, y1 = box
        line, D = self.line[x0:x1], self.body.D[x0:x1]
        if not np.isfinite(line).any():
            return box, ""
        inside = self.img[:, x0:x1] > 0
        top, bottom = inside.argmax(0).max(), (len(inside) - inside[::-1].argmax(0)).min()
        for margin in self.c["stripe_margins"]:
            half = self.body.thickness[x0:x1] / 2 + margin * D
            if row == 0:
                a, b = max(np.nanmax(self.shifted_limit[x0:x1]), top), np.nanmin(line - half)
            else:
                a, b = np.nanmax(line + half), min(bottom, np.nanmin(self.ventral_limit[x0:x1]))
            a, b = int(np.ceil(a)), int(np.floor(b))
            ya, yb = y0, y1
            if row == 0 and y1 > b or row == 2 and y0 >= a and y1 > b:
                ya, yb = max(a, b - (y1 - y0)), b
            elif y0 < a:
                ya, yb = a, min(b, a + y1 - y0)
            if yb - ya >= self.c["min_box_height"]:
                moved = x0, ya, x1, yb
                return (None, "off_body") if (cut(self.img, moved) == 0).any() else (moved, "")
        return None, "no_room"

    def control(self, field, names, box, bars):
        x0, y0, x1, y1 = box
        W, H = x1 - x0, y1 - y0
        step = self.height / 3
        bar_w = scaled(*grid_cell(max(int(step), 6), int(self.height), 0), 0.5)
        bar_w = bar_w[2] - bar_w[0]
        xm, _, cell_w, _ = grid_cell(max(W, 6), H, 1)
        x = (x0 + x1) / 2
        a = max([b + step / 2 for b in bars if b < x], default=x0 + int(xm - cell_w / 2))
        b = min([b - step / 2 for b in bars if b > x], default=x0 + int(xm + cell_w / 2))
        if b - a < bar_w / 2:
            a, b = (a + b) / 2 - bar_w / 4, (a + b) / 2 + bar_w / 4
        a, b = int(max(a, 0)), int(min(b, self.img.shape[1]))
        xs, rows = np.arange(a, b), np.arange(self.img.shape[0])[:, None]
        for row in (0, 2):
            roi = names[row]
            _, yc, cell_w, cell_h = grid_cell(W, H, row)
            half_box = scaled(0, 0, cell_w, cell_h, 0.5)
            w, h = max(half_box[2] - half_box[0], bar_w), half_box[3] - half_box[1]
            top, bottom = y0 + int(yc - cell_h / 2) - H / 6, y0 + int(yc + cell_h / 2) + (H / 6 if row == 0 else 0)
            free = False
            for margin in self.c["stripe_margins"]:
                half = self.body.thickness[xs] / 2 + margin * self.body.D[xs]
                if row == 0:
                    lo, hi = np.maximum(self.shifted_limit[xs], top), np.minimum(self.line[xs] - half, bottom)
                else:
                    lo, hi = np.maximum(self.line[xs] + half, top), np.minimum(self.ventral_limit[xs], bottom)
                allowed = np.zeros(self.img.shape, bool)
                allowed[:, a:b] = (rows >= lo) & (rows + 1 <= hi)
                allowed &= (self.img > 0) & (self.img < 255) & ~self.taken
                free = free or bool(allowed.any())
                found = search_pale(self.img, allowed, w, h, self.c)
                if found:
                    self.add(roi, "no_marking", field, row, found)
                    break
            else:
                self.skip(roi, "no_room" if free else "no_free_area")


def window_sum(a, w, h):
    s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def search_pale(img, allowed, w, h, c):
    ys, xs = np.nonzero(allowed)
    if not ys.size:
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = int(min(w, x1 - x0)), int(min(h, y1 - y0))
    if h < c["min_box_height"]:
        return None
    ok = window_sum(allowed[y0:y1, x0:x1].astype(float), w, h) >= w * h - 0.5
    if not ok.any():
        return None
    g = img[y0:y1, x0:x1].astype(float)
    mean = window_sum(g, w, h) / (w * h)
    std = np.sqrt(np.maximum(window_sum(g * g, w, h) / (w * h) - mean ** 2, 0))
    score = np.full(ok.shape, np.inf)
    score[ok] = rescale(std[ok]) + rescale(255 - mean[ok]) * c["darkness_weight"]
    dy, dx = np.unravel_index(np.argmin(score), score.shape)
    x, y = int(x0 + dx), int(y0 + dy)
    box, center = box_at(x + w / 2, y + h / 2, w, h), (round(x + w / 2), round(y + h / 2))
    if not cut(allowed, box).all():
        box, center = (x, y, x + w, y + h), (x + w // 2, y + h // 2)
    return grow(img, allowed, box, center, dark=False)


def widen_thin(img, boxes, c):
    """Stripe boxes narrower than min_stripe_width are widened to it, around their centre and only into skin that no other
    box covers (less where that much is not free). A narrow box averages few pixels and its value jumps from frame to
    frame; along the stripe a wider box stays on the marking, which does not hold for the other boxes."""
    used = np.zeros(img.shape, int)
    for b in boxes:
        cut(used, b["box"])[...] += 1
        b["widened"] = 0
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        if b["type"] != "stripe" or x1 - x0 >= c["min_stripe_width"]:
            continue
        cut(used, b["box"])[...] -= 1
        free = ((img[y0:y1] > 0) & (used[y0:y1] == 0)).all(0)
        for w in range(c["min_stripe_width"], x1 - x0, -1):
            starts = [a for a in range(max(x1 - w, 0), min(x0, img.shape[1] - w) + 1) if free[a:a + w].all()]
            if starts:
                a = min(starts, key=lambda v: abs(v + w / 2 - (x0 + x1) / 2))
                b["box"], b["widened"] = (a, y0, a + w, y1), 1
                break
        cut(used, b["box"])[...] += 1


def score_frame(img, kp, c):
    H, W = img.shape
    # px; might need to be adjusted for another setup
    if not (1 <= W / H <= 4 and H > 100 and W > 200):
        return "crop_size", "", [], {}
    body, height = body_of(img), field_size(img)
    bars, gaps = place_fields(img, body, kp, height, c["fields"])
    line, source = stripe_line(img, body, kp, c["stripe"])
    frame = Frame(img, body, line, height, c["boxes"])
    placed = {}
    for name, (x, w) in {**bars, **gaps}.items():
        names = BAR_FIELDS.get(name) or GAP_FIELDS[name]
        box, why = frame.field_box(x, w)
        if box is None:
            for roi in names:
                frame.skip(roi, why)
            continue
        placed[name] = box
        frame.markings(name, names, box)
    for name in gaps:
        if name in placed:
            frame.control(name, GAP_FIELDS[name], placed[name], [x for x, _ in bars.values()])
    flag_positions(frame.boxes, {n: x for n, (x, _) in bars.items() if n in placed}, body, kp, c["boxes"])
    widen_thin(img, frame.boxes, c["boxes"])
    scored = [{**b, "mean": float(np.average(cut(img, b["box"])))} for b in frame.boxes]
    return "ok", source, scored, frame.unscored


def flag_positions(boxes, bars, body, kp, c):
    """front_field: the front-most bar field lies in front of the first bar. rear_strip: flank-control and stripe boxes
    on the last bars, which merge below the stripe."""
    front = min((n for n in bars if n.startswith("anterior")), key=bars.get, default=None)
    if front and bars[front] >= kp[PELVIC, 0] + c["front_margin"] * body.L:
        front = None
    x = kp[ANAL_END, 0]
    rear = x - c["rear_margin"] * body.D[int(np.clip(round(x), 0, len(body.D) - 1))]
    for b in boxes:
        behind = b["type"] in ("no_marking", "stripe") and (b["box"][0] + b["box"][2]) / 2 > rear
        b["pos_flag"] = "front_field" if front and b["field"] == front else "rear_strip" if behind else ""
