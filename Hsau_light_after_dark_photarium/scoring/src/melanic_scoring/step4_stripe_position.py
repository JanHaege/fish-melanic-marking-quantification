import numpy as np
from scipy.ndimage import median_filter

N = 161
DEPTH = np.linspace(0, 1, N)
STEP = DEPTH[1]
MIN_CONTRAST = 4


def remove_trend(profile, width):
    p = np.asarray(profile, float)
    ok = np.isfinite(p)
    if ok.sum() < 5:
        return p
    q = np.interp(np.arange(len(p)), np.flatnonzero(ok), p[ok])
    return np.where(ok, p - median_filter(q, size=max(int(width) | 1, 3), mode="nearest"), np.nan)


def rectify(img, body, trend):
    out = np.full((N, img.shape[1]), np.nan)
    for x in range(int(body.x0), int(body.x1) + 1):
        top, D = body.top[x], body.D[x]
        if not (np.isfinite(top) and D > 5):
            continue
        v = img[np.clip(np.round(top + DEPTH * D).astype(int), 0, img.shape[0] - 1), x].astype(float)
        v[v <= 5] = np.nan
        out[:, x] = remove_trend(v, trend * (N - 1))
    return out


class FieldMeans:

    def __init__(self, r):
        ok = np.isfinite(r)
        self.sum = np.pad(np.where(ok, r, 0).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        self.n = np.pad(ok.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def __call__(self, r0, r1, c0, c1):
        def total(a):
            return a[r1, c1] - a[r0, c1] - a[r1, c0] + a[r0, c0]
        n = total(self.n)
        with np.errstate(all="ignore"):
            return np.where(n > 0.6 * (r1 - r0) * (c1 - c0), total(self.sum) / np.maximum(n, 1), np.nan)


def scan(means, body, heights, widths, centres, below=None, near=None):
    best = None
    for height in heights:
        h = max(int(round(height / STEP)), 2)
        rows = np.arange(int(0.03 / STEP) + h + h // 2, int(0.97 / STEP) - h - h // 2)
        if below is not None:
            rows = rows[(rows - h / 2) * STEP > below["row"] + below["height"] / 2]
        if near is not None:
            rows = rows[np.abs(rows * STEP - near) <= 0.04]
        for width in widths:
            w = max(int(round(width * body.L)), 3)
            cols = centres[(centres - 1.5 * w >= body.x0) & (centres + 1.5 * w <= body.x1)]
            if not len(rows) or not len(cols):
                continue
            r, c = np.meshgrid(rows - h // 2, cols - w // 2, indexing="ij")
            m = [[means(r + i * h, r + (i + 1) * h, c + j * w, c + (j + 1) * w) for j in (-1, 0, 1)] for i in (-1, 0, 1)]
            pale = (m[0][0] + m[0][2] + m[2][0] + m[2][2]) / 4
            contrast = np.mean([pale - d for d in (m[1][0], m[1][1], m[1][2], m[0][1], m[2][1])], axis=0)
            if not np.isfinite(contrast).any():
                continue
            i, j = np.unravel_index(np.nanargmax(contrast), contrast.shape)
            if best is None or contrast[i, j] > best["contrast"]:
                best = dict(contrast=float(contrast[i, j]), row=float(rows[i] * STEP), height=float(h * STEP),
                            x=float(cols[j]), w=float(w), width=float(width))
    return best


def find_template(means, body, below=None):
    centres = np.arange(int(body.x0 + 0.40 * body.L), int(body.x0 + 0.65 * body.L) + 1, 4)
    coarse = scan(means, body, np.arange(0.10, 0.301, 0.02), np.arange(0.035, 0.1001, 0.005), centres, below)
    if coarse is None:
        return None
    heights = np.clip(np.arange(coarse["height"] - 0.02, coarse["height"] + 0.0201, 0.01), 0.10, 0.30)
    widths = np.clip(np.arange(coarse["width"] - 0.005, coarse["width"] + 0.00501, 0.0025), 0.035, 0.10)
    fine = scan(means, body, np.unique(heights), np.unique(widths), int(coarse["x"]) + np.arange(-4, 5), below,
                coarse["row"])
    return fine if fine is not None and fine["contrast"] >= coarse["contrast"] else coarse


def dark_row(r, a, b, row, height, reach):
    """Darkest row within +-reach of row in the columns a..b, against the skin above and below it. Returns row (middle
    of the dark run), height and contrast; row and height unchanged where the contrast is too low."""
    with np.errstate(all="ignore"):
        p = np.nanmedian(r[:, a:b], axis=1)
    h = max(int(round(height / STEP)), 2)
    best = None
    for i in range(int((row - reach) / STEP), int((row + reach) / STEP) + 1):
        if i - h < 0 or i + h >= N:
            continue
        j = i - h // 2
        with np.errstate(all="ignore"):
            dark, skin = np.nanmean(p[j:j + h]), np.nanmedian(np.r_[p[j - h:j], p[j + h:j + 2 * h]])
        if np.isfinite(skin - dark) and (best is None or skin - dark > best[1]):
            best = i, skin - dark, (dark + skin) / 2
    if best is None:
        return row, height, np.nan
    i, contrast, half = best
    if contrast < MIN_CONTRAST:
        return row, height, contrast
    i0 = i1 = i
    while i0 > 0 and p[i0 - 1] < half and (i - i0) * STEP < 0.2:
        i0 -= 1
    while i1 + 1 < N and p[i1 + 1] < half and (i1 - i) * STEP < 0.2:
        i1 += 1
    return (i0 + i1) / 2 * STEP, float(np.clip((i1 - i0 + 1) * STEP, 0.10, 0.32)), contrast


def bar_level(r, x, w, row, height):
    h, j, a, b = max(int(round(height / STEP)), 2), int(round(row / STEP)), int(x - w / 2), int(x + w / 2)
    j -= h // 2
    with np.errstate(all="ignore"):
        return np.nanmean(np.r_[r[max(j - h, 0):max(j, 0), a:b].ravel(), r[j + h:j + 2 * h, a:b].ravel()])


def find_stripe(r, body, bar_spacing, lower_ratio, reach):
    """The stripe row in each bar-free gap between the bars. Of two clear dark rows the lower one counts (the upper one
    is the dorsolateral stripe). From the template outwards: next bar, then the stripe row in the gap, within +-reach
    of the last one. Returns the template and the line (crop rows), or None."""
    means = FieldMeans(r)
    t = find_template(means, body)
    if t is None or t["contrast"] < MIN_CONTRAST:
        return None
    lower = find_template(means, body, below=t)
    if lower is not None and lower["contrast"] >= max(MIN_CONTRAST, lower_ratio * t["contrast"]):
        t = lower
    row, height, contrast = dark_row(r, int(t["x"] - 1.5 * t["w"]), int(t["x"] + 1.5 * t["w"]), t["row"], t["height"],
                                     reach)
    t.update(row=row, height=height)
    w, spacing = t["w"], bar_spacing * body.L
    first, last = body.x0 + 0.06 * body.L, body.x1 - 0.06 * body.L
    points = []
    for d in (-1, 1):
        a, b = sorted((int(t["x"] + d * w / 2), int(t["x"] + d * 1.5 * w)))
        points.append(((a + b) / 2, t["row"]))
        x, row, height = t["x"], t["row"], t["height"]
        while True:
            c = np.arange(x + d * 0.6 * spacing, x + d * 1.4 * spacing, d * 2.0)
            c = c[(c - w / 2 >= first) & (c + w / 2 <= last)]
            if not len(c):
                break
            level = np.array([bar_level(r, v, w, row, height) for v in c])
            bar = x + d * spacing
            if np.isfinite(level).any():
                j = int(np.nanargmin(level))
                if bar_level(r, (x + c[j]) / 2, w, row, height) - level[j] >= 2:
                    bar = float(c[j])
            if bar - w / 2 < first or bar + w / 2 > last:
                break
            a, b = sorted((int(x + d * w / 2), int(bar - d * w / 2)))
            if b - a >= 4:
                row, height, _ = dark_row(r, a, b, float(np.clip(row, 0.08, 0.92)), height, reach)
                points.append(((a + b) / 2, row))
            x = bar
    px, rows = zip(*sorted(points))
    line = np.full(r.shape[1], np.nan)
    xs = np.arange(int(min(px)), int(max(px)) + 1)
    line[xs] = body.top[xs] + np.interp(xs, px, rows) * body.D[xs]
    return t, line


def contrast_along_body(r, body, row, height):
    w = max(int(0.06 * body.L), 4)
    c = [dark_row(r, a, a + w, row, height, 0.03)[2]
         for a in range(int(body.x0 + 0.08 * body.L), int(body.x1 - 0.08 * body.L) - w, w)]
    c = [v for v in c if np.isfinite(v)]
    return float(np.median(c)) if c else np.nan


def dark_rows_along_body(r, body, min_contrast=3.0):
    rows = np.arange(0.08, 0.92, 0.01)
    c = np.array([contrast_along_body(r, body, row, 0.14) for row in rows])
    return [float(rows[i]) for i in range(1, len(c) - 1)
            if c[i] >= min_contrast and c[i] >= np.nanmax(c[max(i - 5, 0):i + 6])]
