import math
import os
import tempfile

import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Affine2D
from PIL import Image
from scipy import stats

import config
import read_export as export
import significance_tests as T
from plot_style import use_journal_fonts
from read_export import FPS
from step1_traces import iris_differences, load_iris_parts

# Fig. S1: the fish
S1_SEX_COLOR = {"female": "#D55E00", "unknown": "#8A8A8A", "male": "#3A1D8A"}
COLS = 3


def tint(color, share):
    return tuple(c + (1 - c) * share for c in mcolors.to_rgb(color))


def fish_photo(fish_ID):
    return np.asarray(Image.open(os.path.join(config.INPUTS, "fish_photos", fish_ID + ".png")).convert("RGB"))


def figure_S1():
    use_journal_fonts()
    info = export.fish_info().sort_values("length_cm", ascending=False)
    by_sex = {s: list(info.index[info.sex == s]) for s in S1_SEX_COLOR}
    photos = {f: fish_photo(f) for f in info.index}

    ref = max(p.shape[0] for p in photos.values())
    size = lambda share: int(share * ref)
    col_gap, row_gap, pad_x, pad_y = size(0.015), size(0.012), size(0.06), size(0.015)
    header, band_gap, outer, label_pad = size(0.24), size(0.025), size(0.02), max(4, size(0.012))
    col_w = [max(photos[f].shape[1] for fs in by_sex.values() for f in fs[j::COLS]) for j in range(COLS)]
    col_x = [sum(col_w[:j]) + j * col_gap for j in range(COLS)]
    grid_w = sum(col_w) + (COLS - 1) * col_gap
    panel_w = grid_w + 2 * pad_x
    rows = {s: [fs[i:i + COLS] for i in range(0, len(fs), COLS)] for s, fs in by_sex.items()}
    row_h = {s: [max(photos[f].shape[0] for f in r) for r in rs] for s, rs in rows.items()}
    panel_h = {s: header + sum(h) + (len(h) - 1) * row_gap + 2 * pad_y for s, h in row_h.items()}
    W = panel_w + 2 * outer
    H = 2 * outer + sum(panel_h.values()) + 2 * band_gap

    fig = plt.figure(figsize=(W / 300.0, H / 300.0), facecolor="white")
    background = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    background.axis("off")
    top = outer
    for s, color in S1_SEX_COLOR.items():
        background.add_patch(FancyBboxPatch((outer, top), panel_w, panel_h[s],
                                            boxstyle=f"round,pad=0,rounding_size={size(0.04)}", linewidth=3.0,
                                            edgecolor=color, facecolor=tint(color, 0.88), zorder=0))
        background.text(outer + pad_x, top + pad_y + header * 0.45, f"{s.capitalize()}   (n = {len(by_sex[s])})",
                        ha="left", va="center", fontsize=max(10.0, ref / 45.0), fontweight="bold", color=color, zorder=3)
        y = top + pad_y + header
        for row, height in zip(rows[s], row_h[s]):
            used = sum(col_w[:len(row)]) + (len(row) - 1) * col_gap
            for j, f in enumerate(row):
                h, w = photos[f].shape[:2]
                px = outer + pad_x + (grid_w - used) // 2 + col_x[j] + (col_w[j] - w) // 2
                py = y + (height - h) // 2
                ax = fig.add_axes([px / W, (H - py - h) / H, w / W, h / H])
                ax.axis("off")
                ax.imshow(photos[f])
                ax.text(w - label_pad, h - label_pad, f"{info.length_cm[f]:.1f} cm", ha="right", va="bottom",
                        fontsize=max(6.0, ref / 78.0), color="0.1", linespacing=1.1,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            y += height + row_gap
        top += panel_h[s] + band_gap
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S1.png"), dpi=150, facecolor="white",
                bbox_inches="tight", pad_inches=0.05)


# Fig. S3: the keypoint model
OUTLINE = [6, 5, 4, 13, 12, 11, 10, 9, 8, 7, 6]
PHOTO_ALPHA = 0.60
WIDTH_IN, TITLE_H_IN, GAP_IN = 7.0, 0.28, 0.12


def head_left_dorsal_up(points):
    angle = -math.atan2(points[11, 1] - points[0, 1], points[11, 0] - points[0, 0])
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    points = (turn @ points.T).T
    if points[[3, 12], 1].mean() < points[[9, 10], 1].mean():
        points[:, 1] *= -1.0
    return points


def similarity(source, target):
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    m = s.sum() / (a ** 2).sum() * (u @ vt).T
    return m, target.mean(0) - m @ source.mean(0)


def draw_photo(ax, keypoints, template):
    img = np.asarray(Image.open(os.path.join(config.INPUTS, "drawings", "fish_cutout.png"))) / 255.0
    m, shift = similarity(keypoints, template)
    to_template = Affine2D(np.vstack([np.c_[m, shift], [0, 0, 1]])) + ax.transData
    h, w = img.shape[:2]
    img[..., 3] *= PHOTO_ALPHA
    ax.imshow(img, extent=(0, w, h, 0), transform=to_template, zorder=0.5, interpolation="bilinear")
    y, x = np.nonzero(img[..., 3])
    visible = (m @ np.c_[x, y].T.astype(float)).T + shift
    return visible.min(0), visible.max(0)


def draw_model(path):
    model = pd.read_csv(os.path.join(config.INPUTS, "keypoint_model.csv"), float_precision="round_trip")
    template = head_left_dorsal_up(model[["x", "y"]].to_numpy())
    weight = np.log10(model.weight.to_numpy())
    norm = plt.Normalize(weight.min(), weight.max())

    fig = plt.figure(figsize=(10.2, 4.2))
    ax = fig.add_subplot()
    fig.subplots_adjust(left=0.01, right=0.82, top=0.90, bottom=0.06)
    outline = template[np.array(OUTLINE) - 1]
    ax.plot(outline[:, 0], outline[:, 1], "-", color="0.55", lw=1.4, zorder=1)
    points = ax.scatter(template[:, 0], template[:, 1], s=240, c=weight, cmap="viridis", norm=norm,
                        edgecolors="black", linewidths=1.1, zorder=3, clip_on=False)
    for n, (x, y), w in zip(model.keypoint, template, weight):
        ax.annotate(str(n), (x, y), ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if norm(w) < 0.55 else "black", zorder=4)
    ax.set_aspect("equal")
    ax.axis("off")
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px, py = 0.04 * (x1 - x0), 0.14 * (y1 - y0)
    low, high = draw_photo(ax, model[["photo_x", "photo_y"]].to_numpy(), template)
    pad = 0.02 * (high[0] - low[0])
    ax.set_xlim(min(x0 - px, low[0] - pad), max(x1 + px, high[0] + pad))
    ax.set_ylim(min(y0 - py, low[1] - pad), max(y1 + py, high[1] + pad))
    ax.set_anchor("W")
    bar = fig.colorbar(points, ax=[ax], location="bottom", fraction=0.04, pad=0.04, aspect=45, shrink=0.6)
    bar.set_label("Prediction weight  (log$_{10}$, higher = more reliable)", fontsize=11)
    bar.ax.tick_params(labelsize=10)
    fig.savefig(path, dpi=300, bbox_inches="tight")


def figure_S3():
    use_journal_fonts()
    with tempfile.TemporaryDirectory() as folder:
        draw_model(os.path.join(folder, "model.png"))
        panels = [("A  Anatomical keypoints", plt.imread(config.FIGS3A_PANEL)),
                  ("B  Procrustes keypoint model", plt.imread(os.path.join(folder, "model.png")))]
    heights = [WIDTH_IN * img.shape[0] / img.shape[1] for _, img in panels]
    total = sum(heights) + 2 * TITLE_H_IN + GAP_IN
    fig = plt.figure(figsize=(WIDTH_IN, total))
    top = total
    for (title, img), h in zip(panels, heights):
        fig.text(0.0, (top - 0.04) / total, title, ha="left", va="top", fontsize=11, fontweight="bold")
        bottom = top - TITLE_H_IN - h
        ax = fig.add_axes([0.0, bottom / total, 1.0, h / total])
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")
        top = bottom - GAP_IN
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S3.png"), dpi=300, facecolor="white",
                bbox_inches="tight", pad_inches=0.03)


# Fig. S5: the intraorbital stripe
STRIPE, REST = "#CC79A7", "#56B4E9"
S5_SEX_COLOR = {"female": "#E69F00", "male": "#0072B2"}
EYES = [("Typical\nfemale", "female", "IEB00820"), ("Reverse-pattern\nfemale", "female", "IEB00816"),
        ("Typical\nmale", "male", "IEB00812")]
REVERSED = "IEB00816"
WEDGES = [(60, 150, STRIPE), (240, 330, STRIPE), (150, 240, REST), (330, 420, REST)]
TILE, UPSCALE = 96, 6
DASHES = (0, (4, 2.5))
S5_TITLE = dict(fontsize=11, fontweight="bold")


def eye_tile(crop):
    img = cv2.imread(os.path.join(config.INPUTS, "eye_crops", crop + ".png"))
    small = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)[:, :, ::-1]


def ring_part(c, start, end):
    """Outline of a part of the iris ring in a crop: from the enlarged pupil ellipse to the outer circle."""
    angle = np.radians(np.linspace(start, end, 60))
    inner = 1 / np.hypot(np.cos(angle - c.theta) / c.inner_a, np.sin(angle - c.theta) / c.inner_b)
    radius = np.r_[np.full(60, c.r_outer), inner[::-1]]
    angle = np.r_[angle, angle[::-1]]
    return np.c_[c.x + radius * np.cos(angle), c.y + radius * np.sin(angle)]


def panel_eyes(fig, cell, fish_means):
    crops = pd.read_csv(os.path.join(config.INPUTS, "eye_crops.csv"), index_col="crop")
    cell = cell.subgridspec(3, 2, wspace=0.04, hspace=0.30)
    for i, (label, sex, fish_ID) in enumerate(EYES):
        for j, t in enumerate((0, 55)):
            ax = fig.add_subplot(cell[i, j])
            ax.set_axis_off()
            name = f"{fish_ID}_{t}s"
            ax.imshow(eye_tile(name), interpolation="lanczos")
            c = crops.loc[name]
            scale = TILE / c.size_px * UPSCALE
            for a, b, color in WEDGES:
                ax.add_patch(Polygon(ring_part(c, a, b) * scale, fill=False, edgecolor=color, lw=1.0, alpha=0.9))
            if i == 0:
                ax.set_title(f"{t} s", pad=4, **S5_TITLE)
            if j == 0:
                ax.text(-0.10, 0.5, label, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=10,
                        fontweight="bold", color=S5_SEX_COLOR[sex], multialignment="center")
            else:
                ax.text(-0.02, -0.03, f"{fish_means[sex, fish_ID]:+.1f}".replace("-", "−"), transform=ax.transAxes, ha="center",
                        va="top", fontsize=8, color="0.2")
            if i == j == 0:
                ax.text(-0.30, 1.30, "A  Example eyes", transform=ax.transAxes, va="bottom", **S5_TITLE)


def panel_time(ax, letter, sex, parts, recordings):
    d = parts[parts.sex == sex]
    for column, color in (("stripe", STRIPE), ("rest", REST)):
        mean = d.groupby(["fish_ID", "t_s"])[column].mean().groupby("t_s").mean()
        ax.plot(mean.index, mean, color=color, lw=2.2)
        if sex == "female":
            one = d[d.fish_ID == REVERSED].groupby("t_s")[column].mean().rolling(int(2 * FPS) + 1, center=True, min_periods=1).mean()
            ax.plot(one.index, one, color=color, lw=1.5, ls=DASHES)
    ax.set_xlim(0, 60)
    ax.set_title(f"{d.fish_ID.nunique()} fish, {recordings} recordings", fontsize=9, color=S5_SEX_COLOR[sex], loc="left")
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("Time after light onset (s)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.16 if letter == "B" else -0.10, 1.16, f"{letter}  Iris parts over time: {sex}s", transform=ax.transAxes, **S5_TITLE)


def panel_fish(ax, fish_means):
    values = {sex: fish_means[sex] for sex in S5_SEX_COLOR}
    boxes = ax.boxplot(list(values.values()), vert=False, positions=[2, 1], widths=0.5, patch_artist=True, showfliers=False,
                       medianprops=dict(color="black", lw=1.5), whiskerprops=dict(color="dimgray"),
                       capprops=dict(color="dimgray"))["boxes"]
    rng = np.random.default_rng(0)
    for box, y, (sex, v) in zip(boxes, (2, 1), values.items()):
        box.set(facecolor=S5_SEX_COLOR[sex], alpha=0.4, edgecolor="dimgray")
        y = y + rng.uniform(-0.12, 0.12, len(v))
        reverse = v.index == REVERSED
        typical = v.index.isin([fish for _, _, fish in EYES]) & ~reverse
        look = dict(color=S5_SEX_COLOR[sex], edgecolor="black")
        other = ~(typical | reverse)
        ax.scatter(v[other], y[other], s=28, lw=0.4, zorder=3, **look)
        ax.scatter(v[typical], y[typical], s=28, lw=0.4, zorder=4, **look)
        ax.scatter(v[typical], y[typical], s=110, facecolors="none", edgecolors="black", lw=1.2, zorder=4)
        ax.scatter(v[reverse], y[reverse], s=85, marker="^", lw=1.0, zorder=4, **look)
    ax.axvline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    point = lambda marker, size, face, edge, label: Line2D([0], [0], ls="none", marker=marker, ms=size, mfc=face, mec="black",
                                                           mew=edge, label=label)
    ax.legend(handles=[point("o", 5.5, "0.75", 0.4, "One fish (median)"), point("o", 10, "none", 1.2, "Shown in A"),
                       point("^", 7.5, "0.75", 1.0, "Reverse-pattern female")],
              loc="lower left", frameon=False, fontsize=8, handletextpad=0.3)
    ax.set_yticks([2, 1])
    ax.set_yticklabels([f"{sex.capitalize()}s\n({len(v)} fish)" for sex, v in values.items()], fontsize=9)
    for label, color in zip(ax.get_yticklabels(), S5_SEX_COLOR.values()):
        label.set_color(color)
    ax.set_xlabel("Intraorbital stripe − rest of the iris (100 − L*)", fontsize=9)
    ax.set_ylim(0.15, 2.45)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    mantissa, exponent = f"{T.mann_whitney(*values.values())['p']:.1e}".split("e")
    ax.text(0.99, 0.72, f"Females vs males:\nMann–Whitney U,\n$P$ = {mantissa} × 10$^{{{int(exponent)}}}$",
            transform=ax.transAxes, ha="right", va="center", fontsize=8.5)
    ax.text(-0.075, 1.08, "D  Intraorbital stripe minus rest of the iris, per fish", transform=ax.transAxes, **S5_TITLE)


def figure_S5():
    use_journal_fonts()
    parts = load_iris_parts()
    per_recording, fish_means = iris_differences(parts)
    fig = plt.figure(figsize=(10.8, 5.8))
    gs = fig.add_gridspec(2, 3, wspace=0.55, hspace=0.42)
    panel_eyes(fig, gs[:, 0], fish_means)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_b)
    for ax, letter, sex in ((ax_b, "B", "female"), (ax_c, "C", "male")):
        panel_time(ax, letter, sex, parts, len(per_recording[sex]))
    ax_b.set_ylabel("Iris marking intensity (100 − L*)", fontsize=9)
    fig.legend(handles=[Line2D([0], [0], color=STRIPE, lw=2.2, label="Intraorbital stripe"),
                        Line2D([0], [0], color=REST, lw=2.2, label="Rest of the iris"),
                        Line2D([0], [0], color="0.35", lw=1.5, ls=DASHES, label="Reverse-pattern female")],
               loc="upper center", bbox_to_anchor=(0.735, 1.06), ncol=3, frameon=False, fontsize=9)
    panel_fish(fig.add_subplot(gs[1, 1:]), fish_means)
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S5.png"), dpi=300, bbox_inches="tight")


# Fig. S6: the camera calibration
MIN_FRAMES, MIN_R2 = 6, 0.99
CAMERAS = ["pi1_left", "pi1_right", "pi2_left", "pi2_right", "pi3_left", "pi3_right"]
CAMERA_NAME = {c: f"Camera {i + 1}" for i, c in enumerate(CAMERAS)}
SETUP_COLOR = {"pi1": "#1b9e77", "pi2": "#d95f02", "pi3": "#7570b3"}
SCORED = config.MARKINGS + ["no_marking"]
PIXEL_LABEL = "Pixel value (0–255)"
S6_TITLE = dict(loc="left", fontweight="bold", fontsize=9.5)
INFO = dict(bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", lw=0.6, alpha=0.9), linespacing=1.15, zorder=6,
            fontsize=7)


def passes(patches):
    p = patches.sort_values("l_star")
    return (p.n_frames.max() >= MIN_FRAMES and (np.diff(p.value) > 0).all()
            and stats.linregress(p.value, p.l_star).rvalue ** 2 >= MIN_R2)


def calibration():
    folder = os.path.join(config.INPUTS, "calibration")
    readings = pd.read_csv(os.path.join(folder, "checker_patches.csv"))
    patches = readings.groupby(["unit", "video_ID", "patch_index"]).agg(
        value=("value", "mean"), l_star=("l_star", "first"), n_frames=("value", "size")).reset_index()
    patches = patches.groupby("video_ID").filter(passes)
    cards = pd.read_csv(os.path.join(folder, "reference_patches.csv")).groupby("video_ID")[["white_up_avg", "black_up_avg"]].mean()
    cards.columns = ["white", "black"]
    cards = patches.drop_duplicates("video_ID")[["video_ID", "unit"]].merge(cards, on="video_ID")
    fits = {u: stats.linregress(p.value, p.l_star) for u, p in patches.groupby("unit")}
    for c in ("white", "black"):
        cards[c + "_l_star"] = [fits[u].slope * v + fits[u].intercept for u, v in zip(cards.unit, cards[c])]
    return patches, cards


def reference_levels(sides):
    g = sides[sides.light_on].groupby(["fish_ID", "day", "side"]).agg(
        white=("white_ref", "mean"), black=("black_ref", "mean")).reset_index()
    camera = pd.DataFrame([dict(fish_ID=m["fish"], day=m["day"], side=m["side"], camera=m["pi"] + "_" + m["side"])
                           for _, m in export.recordings()]).drop_duplicates()
    return g.merge(camera, on=["fish_ID", "day", "side"])


def panel_response(ax, patches):
    n = patches.video_ID.nunique()
    mean = patches.groupby(["unit", "patch_index"]).agg(value=("value", "mean"), l_star=("l_star", "first"))
    fit = stats.linregress(mean.l_star, mean.value)
    ax.scatter(mean.l_star, mean.value, s=24, color="0.25", alpha=0.8, linewidths=0, zorder=3)
    x = np.array([15, 100])
    ax.plot(x, fit.slope * x + fit.intercept, color="#c0392b", lw=2.2, zorder=4)
    ax.set_xlabel("ColorChecker lightness L*")
    ax.set_ylabel(PIXEL_LABEL)
    ax.set_title("A  Camera response vs L*", **S6_TITLE)
    ax.text(0.03, 0.97, f"Pooled fit R² = {fit.rvalue ** 2:.3f}\n1 point = camera × patch\n6 cameras, {n}\n"
                        "calibration videos", transform=ax.transAxes, va="top", ha="left", **INFO)
    ax.set_ylim(0, 185)
    ax.grid(alpha=0.25)


def panel_references(ax, patches, cards):
    mean = patches.groupby("patch_index").agg(value=("value", "mean"), l_star=("l_star", "first"))
    fit = stats.linregress(mean.l_star, mean.value)
    x = np.linspace(0, 100, 50)
    ax.plot(x, fit.slope * x + fit.intercept, color="0.4", lw=1.5, zorder=1, label=f"Checker fit (R²={fit.rvalue ** 2:.3f})")
    ax.scatter(mean.l_star, mean.value, s=45, color="0.25", zorder=3, label="Neutral patches")
    for c, color in (("white", "#e8820e"), ("black", "#2166ac")):
        value, l_star = cards[c].mean(), cards[c + "_l_star"].mean()
        ax.plot([l_star, l_star], [0, value], color=color, ls="--", lw=1.2, zorder=2)
        ax.plot([0, l_star], [value, value], color=color, ls="--", lw=1.2, zorder=2)
        ax.scatter([l_star], [value], s=55, color=color, zorder=4, label=f"{c.capitalize()} reference: L* {l_star:.1f}")
    ax.set_xlabel("ColorChecker lightness L*")
    ax.set_xlim(0, 103)
    ax.set_title("B  Color reference lightness", **S6_TITLE)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    ax.text(0.89, 0.04, f"Means of {len(cards)}\ncalibration videos\n(6 cameras)", transform=ax.transAxes, ha="right",
            va="bottom", **INFO)
    ax.grid(alpha=0.25)


def panel_markings(ax, sides):
    values = sides[SCORED].to_numpy(float).ravel()
    edges = np.linspace(0.0, 185.0, 40)
    counts, _ = np.histogram(values[np.isfinite(values)], bins=edges)
    share = 100.0 * counts / counts.sum()
    ax.barh(0.5 * (edges[:-1] + edges[1:]), share, height=(edges[1] - edges[0]) * 0.92, color="0.5", edgecolor="none")
    ax.set_xlim(0, share.max() * 1.12)
    ax.locator_params(axis="x", nbins=3)
    ax.grid(alpha=0.25, axis="y")
    ax.set_xlabel("% of values")
    n = len(sides[["fish_ID", "day", "side"]].drop_duplicates())
    ax.text(0.95, 0.97, f"Per-frame values\n{n} videos, {sides.fish_ID.nunique()} fish", transform=ax.transAxes, ha="right",
            va="top", **INFO)
    ax.set_title("C  Marking intensity range\n     (all markings)", **S6_TITLE)


def broken_axis(top, bottom):
    top.set_ylim(150, 184)
    bottom.set_ylim(0, 40)
    top.spines["bottom"].set_visible(False)
    bottom.spines["top"].set_visible(False)
    top.set_ylabel(PIXEL_LABEL)
    top.yaxis.set_label_coords(-0.055, -0.05)
    d = 0.008
    for ax, y in ((top, 0), (bottom, 1)):
        for x in (0, 1):
            ax.plot((x - d, x + d), (y - 4 * d, y + 4 * d), transform=ax.transAxes, color="0.5", clip_on=False, lw=1.0)


def panel_recordings(top, bottom, levels):
    x0, x = 0, pd.Series(0, index=levels.index)
    for i, c in enumerate(CAMERAS):
        d = levels[levels.camera == c].sort_values("day")
        x1 = x0 + len(d) - 1
        x[d.index] = np.arange(x0, x1 + 1)
        color = SETUP_COLOR[c[:3]]
        for ax, ref in ((top, d.white), (bottom, d.black)):
            ax.plot([x0, x1], [ref.mean()] * 2, color="0.2", ls="--", lw=1.0, zorder=2)
            if i % 2:
                ax.axvspan(x0 - 2, x1 + 2, color="0.5", alpha=0.06, zorder=0)
        top.text((x0 + x1) / 2, 182, CAMERA_NAME[c], fontsize=7.5, ha="center", va="top", fontweight="bold", zorder=5,
                 color=color, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
        x0 = x1 + 5
    for ax, ref, marker, alpha in ((top, levels.white, "o", 0.5), (bottom, levels.black, "s", 0.9)):
        ax.scatter(x, ref, s=16, color=[mcolors.to_rgba(SETUP_COLOR[c[:3]], alpha) for c in levels.camera], marker=marker,
                   edgecolors="black", linewidths=0.4, zorder=3)
        ax.set_xlim(-3, x0 - 2)
        ax.set_xticks([])
        ax.grid(alpha=0.25, axis="y")
    top.tick_params(bottom=False)
    broken_axis(top, bottom)
    top.set_title("D  Color reference stability per camera", **S6_TITLE)
    bottom.set_xlabel("Camera")
    bottom.text(0.99, 0.05, f"1 point = 1 video (fish × day × camera side)\n{len(levels)} videos, "
                            f"{levels.fish_ID.nunique()} fish", transform=bottom.transAxes, ha="right", va="bottom", **INFO)
    key = lambda m, color, label: Line2D([0], [0], marker=m, ls="", markerfacecolor=color, markeredgecolor="black",
                                            markeredgewidth=0.4, label=label)
    handles = [key("o", color, f"Setup {s[2]}") for s, color in SETUP_COLOR.items()]
    handles += [key("o", mcolors.to_rgba("0.4", 0.5), "White reference"), key("s", mcolors.to_rgba("0.4", 0.9), "Black reference")]
    bottom.legend(handles=handles, fontsize=7, loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=5, framealpha=0.9,
                  columnspacing=0.9, handletextpad=0.2, borderpad=0.3)


def panel_days(top, bottom, levels):
    mean = levels.groupby(["camera", "day"])[["white", "black"]].mean()
    handles = []
    for c in CAMERAS:
        look = dict(color=SETUP_COLOR[c[:3]], ls="-" if c.endswith("left") else "--",
                    marker="o" if c.endswith("left") else "s", lw=1.3)
        top.plot(mean.loc[c].white, ms=4.5, **look)
        bottom.plot(mean.loc[c].black, ms=4.5, **look)
        handles.append(Line2D([0], [0], ms=5, label=CAMERA_NAME[c], **look))
    for ax, name in ((top, "White reference"), (bottom, "Black reference")):
        ax.set_xlim(0.6, 6.4)
        ax.set_xticks(range(1, 7))
        ax.grid(alpha=0.25)
        ax.text(0.012, 0.94, name, transform=ax.transAxes, fontsize=7.5, va="top", color="0.3")
    top.tick_params(bottom=False, labelbottom=False)
    broken_axis(top, bottom)
    top.set_title("E  Color reference stability over days", **S6_TITLE)
    bottom.set_xlabel("Recording day")
    bottom.text(0.99, 0.05, f"1 point = mean of one camera's videos on that day (~{len(levels) / len(mean):.0f} fish)\n"
                            f"{len(levels)} videos, {levels.fish_ID.nunique()} fish", transform=bottom.transAxes, ha="right",
                va="bottom", **INFO)
    bottom.legend(handles=handles, fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.62), frameon=False,
                  columnspacing=1.1, handlelength=2.2)


def figure_S6():
    use_journal_fonts()
    patches, cards = calibration()
    sides = pd.read_csv(config.processed("sides"), usecols=SCORED + ["fish_ID", "day", "side", "white_ref",
                                                                       "black_ref", "light_on"])
    levels = reference_levels(sides)

    fig = plt.figure(figsize=(10.5, 9.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.82, 0.82], hspace=0.34)
    row = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 0.55], wspace=0.30)
    ax_a = fig.add_subplot(row[0])
    ax_b, ax_c = (fig.add_subplot(row[i], sharey=ax_a) for i in (1, 2))
    panel_response(ax_a, patches)
    panel_references(ax_b, patches, cards)
    panel_markings(ax_c, sides)
    for ax in (ax_b, ax_c):
        ax.tick_params(labelleft=False)
    for cell, panel in ((gs[1], panel_recordings), (gs[2], panel_days)):
        cell = cell.subgridspec(2, 1, hspace=0.12)
        panel(fig.add_subplot(cell[0]), fig.add_subplot(cell[1]), levels)
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S6.png"), dpi=200, bbox_inches="tight")
