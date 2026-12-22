import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

import config
from plot_style import COLOR, EXEMPLARY_MARKINGS, NAME, insert_schematic, load_exemplary, use_journal_fonts
from read_export import FPS, read_frames

SIZE = 12
SCHEMATIC_BOX = (0.3100, 0.1044, 0.1779, 0.1332)
LAST_LIT_S = 59.5
ORIGIN = (541, 1076)
DASHED = dict(color="black", linewidth=0.9, linestyle="--", alpha=0.6)
GRAY = "#404040"

# Tile size (px), tilt against the eye-peduncle axis (degrees), and where the tile sits: the pupil at these fractions
# of the face tile; the centre of the flank tile at these fractions of the eye-peduncle distance along and across the axis.
FACE, FACE_TILT, PUPIL_AT = (350, 330), -10.0, (0.385, 0.395)
FLANK, FLANK_TILT, FLANK_CENTRE = (607, 324), -3.6, (0.555, -0.045)


def turning_points(t, trace):
    def extreme(v, find, start, end):
        return t[find(v[(t >= start) & (t <= end)])]
    face = trace[["eye", "eyebar"]].mean(axis=1)
    low = extreme(face, pd.Series.idxmin, 1, 10)
    level = trace.stripe[(t >= 40) & (t <= 50)].mean()
    stable = t[(t >= 40) & (trace.stripe >= level - 1)].max()
    times = {"Onset": 0, "Face low": low, "Face high": extreme(face, pd.Series.idxmax, low + 3, 25),
             "Bars peak": extreme(trace.bar, pd.Series.idxmax, 8, 30), "Stable state": stable, "End": 60}
    return {name: round(v * 2) / 2 for name, v in times.items()}


def cut_tile(img, size, centre, angle):
    (w, h), (x, y) = size, np.subtract(centre, ORIGIN)
    img = img[ORIGIN[1]:, ORIGIN[0]:]
    m = cv2.getRotationMatrix2D((x, y), angle, 1.0)
    m[:, 2] += w / 2 - x, h / 2 - y
    return cv2.cvtColor(cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2RGB)


def tiles(onset, times):
    anchors = pd.read_csv(os.path.join(config.INPUTS, "fig2_anchors.csv"), index_col="frame")
    frames = [round(onset + min(t, LAST_LIT_S) * FPS) for t in times]
    images = read_frames(config.EXEMPLARY_VIDEO, set(frames))
    faces, flanks = [], []
    for f in frames:
        a = anchors.loc[f - 2:f + 2].median()
        eye, axis = np.array([a.eye_x, a.eye_y]), np.array([a.ped_x - a.eye_x, a.ped_y - a.eye_y])
        across = np.array([-axis[1], axis[0]])
        turn = cv2.getRotationMatrix2D((0, 0), a.level_deg + FACE_TILT, 1.0)[:, :2]
        offset = (np.array(PUPIL_AT) - 0.5) * FACE
        faces.append(cut_tile(images[f], FACE, (a.pupil_x, a.pupil_y) - np.linalg.solve(turn, offset), a.level_deg + FACE_TILT))
        flanks.append(cut_tile(images[f], FLANK, eye + FLANK_CENTRE[0] * axis + FLANK_CENTRE[1] * across,
                               a.level_deg + FLANK_TILT))
    return faces, flanks


def panel_traces(ax, raw, smoothed, times):
    raw, smoothed = raw[raw.time_s <= 60], smoothed[smoothed.time_s <= 60]
    for m in EXEMPLARY_MARKINGS:
        ax.scatter(raw.time_s, raw[m], color=COLOR[m], s=8, alpha=0.25, edgecolors="none", zorder=1)
        ax.plot(smoothed.time_s, smoothed[m], color=COLOR[m], linewidth=1.5, zorder=2)
    both = pd.concat([raw, smoothed])
    low = np.floor(both[EXEMPLARY_MARKINGS].min().min() - 6.0)
    early = both[EXEMPLARY_MARKINGS][both.time_s <= 22].max().max()
    high = np.ceil(low + (early + 1.0 - low) / 0.64)
    ax.set_ylim(low, high)
    ax.set_xlim(-5, 65)
    ax.set_xticks(range(0, 61, 10))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Time after light onset (s)", fontsize=SIZE, fontweight="bold")
    ax.set_ylabel("Anchored marking intensity (100 − L*)", fontsize=SIZE, fontweight="bold")
    ax.tick_params(labelsize=SIZE - 2, width=1.5)
    for s in ax.spines.values():
        s.set_linewidth(2.0)
        s.set_zorder(6)
    for t in times:
        ax.axvline(t, zorder=4, **DASHED)

    ax.axvspan(-5, 0, facecolor="black", edgecolor="none", zorder=0)
    ax.text(-2.5, (low + high) / 2, "Dark · 2 min · 0 lux", ha="center", va="center", rotation=90, fontsize=SIZE - 3,
            fontweight="bold", color="white", zorder=5)
    ax.text(36, high - 0.07 * (high - low), "Light · 1 min · ~1700 lux", ha="center", va="center", fontsize=SIZE - 3,
            fontweight="bold", color="black", zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#d6d6d6", edgecolor="black", linewidth=1))
    font = dict(weight="bold", size=SIZE - 1)
    names = ax.legend([Line2D([0], [0], linestyle="") for _ in EXEMPLARY_MARKINGS], [NAME[m] for m in EXEMPLARY_MARKINGS],
                      loc="upper left", bbox_to_anchor=(0.3, high), bbox_transform=ax.transData, frameon=False, prop=font,
                      handlelength=0, handletextpad=0, labelcolor=[COLOR[m] for m in EXEMPLARY_MARKINGS])
    names.set_zorder(5)
    for text in names.get_texts():
        text.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.6, pad=1.0))
    ax.add_artist(names)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY, markeredgecolor="none", alpha=0.6,
                              markersize=5, label="Raw"),
                       Line2D([0], [0], color=GRAY, linewidth=1.5, label="Processed")],
              loc="upper center", bbox_to_anchor=(55, high), bbox_transform=ax.transData, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.6, labelcolor=GRAY, prop=font)


def figure_2():
    use_journal_fonts()
    raw, smoothed, onset = load_exemplary()
    times = turning_points(smoothed.time_s[smoothed.time_s <= 60], smoothed[smoothed.time_s <= 60])
    faces, flanks = tiles(onset, times.values())

    n, width, plot_h, plot_gap, gap = len(times), 10.0, 3.3, 0.55, 0.15
    face_h, flank_h = (width / n / (w / h) for w, h in (FACE, FLANK))
    images_h = face_h + flank_h
    fig = plt.figure(figsize=(width, plot_h + plot_gap + face_h + flank_h + gap))
    gs = fig.add_gridspec(2, 1, height_ratios=[plot_h, images_h + gap], hspace=plot_gap / ((plot_h + face_h + flank_h) / 2))
    cells = gs[1].subgridspec(2, n, height_ratios=[face_h, flank_h], wspace=0.02, hspace=gap / (images_h / 2))
    ax = fig.add_subplot(gs[0])
    panel_traces(ax, raw, smoothed, times.values())
    for i, (label, row) in enumerate((("Face", faces), ("Flank", flanks))):
        axes = [fig.add_subplot(cells[i, j]) for j in range(n)]
        for a, img in zip(axes, row):
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            a.spines[:].set_visible(False)
        axes[0].text(-0.04, 0.5, label, transform=axes[0].transAxes, ha="right", va="center", fontsize=SIZE, fontweight="bold",
                     rotation=90)
        if label == "Face":
            for a, (name, t) in zip(axes, times.items()):
                fig.text(0.5, 1.0, f"{name} – {t:g} s", transform=a.transAxes, ha="center", va="center", fontsize=SIZE - 2,
                         zorder=11, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=1))
                fig.add_artist(ConnectionPatch(xyA=(t, ax.get_ylim()[0]), coordsA="data", axesA=ax, xyB=(0.5, 1.0),
                                               coordsB="axes fraction", axesB=a, zorder=10, **DASHED))
            axes[0].text(0.0, 1.08, "B", transform=axes[0].transAxes, fontsize=16, fontweight="bold", va="bottom", ha="right")
    ax.text(0.0, 1.08, "A", transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom", ha="right")
    fig.savefig(os.path.join(config.FIGURES_DIR, "figure_2.png"), dpi=180, bbox_inches="tight")
    insert_schematic("figure_2", SCHEMATIC_BOX)
