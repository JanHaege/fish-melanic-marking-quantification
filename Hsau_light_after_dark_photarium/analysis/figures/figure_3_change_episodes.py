import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import config
import significance_tests as T
from plot_style import COLOR, ENHANCING, FADING, LABEL_SIZE, NAME, draw_marking_boxes, insert_schematic, use_journal_fonts
from read_export import FPS
from step2_change_episodes import load_episodes, per_fish

SIZE = LABEL_SIZE
MIN_SHARE_OF_FISH = 0.5
SCHEMATIC_BOX = (0.656, 0.396, 0.303, 0.417)
TITLE = dict(fontsize=SIZE, color="0.15", loc="left", fontweight="bold", pad=8)
HEADER_Y = 4.42


def panel_traces(ax):
    traces = pd.read_csv(config.processed("group_mean_ref"))
    shown = config.MARKINGS + ["no_marking"]
    for m in shown:
        d = traces[traces.marking == m].sort_values("frame_nr_new")
        d = d[d.n_fish >= d.n_fish.max() * MIN_SHARE_OF_FISH]
        t = d.frame_nr_new / FPS
        ax.fill_between(t, d.ci_lower, d.ci_upper, color=COLOR[m], alpha=0.20, zorder=2, linewidth=0)
        ax.plot(t, d["mean"], color=COLOR[m], linewidth=2.0, zorder=3)
    low, high = traces.ci_lower.min(), traces.ci_upper.max()
    pad = max(1.0, (high - low) * 0.08)
    ax.set_xlim(0.0, 60.0)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlabel("Time after light onset (s)", fontsize=SIZE)
    ax.set_ylabel("Anchored marking intensity (100 − L*)", fontsize=SIZE)
    ax.set_title("Time series of anchored marking intensity, averaged over all fish", **TITLE)
    ax.tick_params(labelsize=SIZE - 2)
    ax.grid(True, alpha=0.20)
    ax.legend([Line2D([0], [0], linestyle="") for _ in shown], [NAME[m] for m in shown], loc="upper left", frameon=False,
              fontsize=SIZE - 1, handlelength=0, handletextpad=0, labelspacing=0.2, labelcolor=[COLOR[m] for m in shown])


def panels_state(axes):
    state = pd.read_csv(config.processed("paling"), index_col=["frame", "fish_ID"])
    p_holm = pd.read_csv(config.table("paling")).p_holm
    low, high = state.min().min() - 1.5, state.max().max() + 8
    rng = np.random.default_rng(3)
    for ax, m, p in zip(axes, config.MARKINGS, p_holm):
        if m in ("stripe", "bar"):
            ax.axhspan(-50, config.PALING_FLOOR, color="0.86", lw=0, zorder=0)
        else:
            ax.axhline(0, color="0.45", lw=0.8, ls="--", zorder=1)
        first, last = state[m]["first"], state[m]["last"]
        jitter = rng.uniform(-0.05, 0.05, len(first))
        for a, b, j in zip(first, last, jitter):
            ax.plot([j, 1 + j], [a, b], color=COLOR[m], alpha=0.35, lw=0.8, zorder=2)
        for x, v in enumerate((first, last)):
            ax.scatter(x + jitter, v, s=8, color=COLOR[m], zorder=3)
        for x, v in enumerate((first, last)):
            ax.hlines(v.median(), x - 0.2, x + 0.2, color="black", lw=1.6, zorder=4)
        ax.set_xlim(-0.4, 1.4)
        ax.set_ylim(low, high)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["After darkness", "End of light"], fontsize=SIZE - 3)
        ax.tick_params(axis="y", labelsize=SIZE - 2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.5, 0.97, f"{NAME[m]}  {T.stars(p)}", transform=ax.transAxes, ha="center", va="top", fontsize=SIZE - 1,
                color=COLOR[m], fontweight="bold", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    for ax in axes[1:]:
        ax.set_yticklabels([])
    key = dict(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=SIZE - 3, frameon=False, labelcolor="0.45")
    axes[1].legend(handles=[Patch(facecolor="0.86", edgecolor="none", label="Paling floor")], handlelength=1.2, **key)
    axes[3].legend(handles=[Line2D([0], [0], color="0.45", lw=0.8, ls="--", label="Flank control")], handlelength=1.6, **key)
    axes[0].set_ylabel("Distance above\nflank control", fontsize=SIZE - 1)
    axes[0].set_title("Marking state after darkness and at the end of the light period", **TITLE)


def brackets(ax, pairs, x_in, x_out, tick):
    p = {frozenset((r.group_a, r.group_b)): r.p_holm for r in pairs.itertuples()}
    of = lambda a, b: p[frozenset((T.NAME[a], T.NAME[b]))]
    across = max(of(a, b) for a in ("stripe", "bar") for b in ("eyebar", "eye"))
    for x, y1, y2, value, weight in ((x_in, 4, 3, of("stripe", "bar"), "normal"), (x_in, 2, 1, of("eyebar", "eye"), "normal"),
                                     (x_out, 3.5, 1.5, across, "bold")):
        ax.plot([x - tick, x, x, x - tick], [y1, y1, y2, y2], color="black", lw=0.9, clip_on=False)
        ax.text(x + tick * 0.6, (y1 + y2) / 2, T.stars(value), va="center", ha="left", fontsize=SIZE - 2, color="black",
                fontweight=weight, clip_on=False)


def header(ax, x, text, **kwargs):
    ax.text(x, HEADER_Y, text, ha="center", va="bottom", fontsize=SIZE - 3, color="0.3", **kwargs)


def panel_direction(ax, share, tests):
    ax.axvspan(-0.04, 0.5, color=FADING, alpha=0.45, zorder=0)
    ax.axvspan(0.5, 1.0, color=ENHANCING, alpha=0.18, zorder=0)
    ax.axvline(0.5, color="0.6", lw=0.9, ls="--", zorder=1)
    draw_marking_boxes(ax, share, (-0.04, 1.05), "Fraction of recordings with a first\nchange episode that enhance",
                       "Response direction of first change episode")
    ax.set_xlim(-0.04, 1.66)
    ax.axvline(1.25, color="0.55", lw=0.6, ymin=0.02, ymax=0.98, clip_on=False)
    for y, p in zip((4, 3, 2, 1), tests.p_holm[tests.test == "sign test vs 0.5"]):
        ax.text(1.125, y, T.stars(p), ha="center", va="center", fontsize=SIZE - 1, fontweight="bold", color="black")
    header(ax, 1.125, "vs 0.5")
    header(ax, 1.455, "between")
    header(ax, 0.23, "fading", style="italic")
    header(ax, 0.75, "enhancing", style="italic")
    brackets(ax, tests[tests.test.str.startswith("Wilcoxon")], 1.31, 1.53, 0.015)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1.0"], fontsize=SIZE - 2)


def panel_duration(ax, duration, tests):
    draw_marking_boxes(ax, duration, (0.0, 25.0), "Duration (s)", "Duration of first change episode")
    ax.set_xlim(0, 34)
    ax.set_xticks(range(0, 26, 5))
    header(ax, 29.5, "between")
    brackets(ax, tests[tests.test.str.startswith("Wilcoxon")], 25.6, 31.0, 0.35)


def schematic_box(fig, ax):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.get_tightbbox(renderer).padded(0.1)
    a = ax.get_window_extent(renderer)
    x0, y0, width, height = a.x0 / fig.dpi, a.y0 / fig.dpi, a.width / fig.dpi, a.height / fig.dpi
    x, y, w, h = SCHEMATIC_BOX
    x, y, w, h = x0 + x * width, y0 + y * height, w * width, h * height
    return (x - page.x0) / page.width, (page.y1 - (y + h)) / page.height, w / page.width, h / page.height


def figure_3():
    use_journal_fonts()
    fish = per_fish(load_episodes("episodes_ref"))
    tests = pd.read_csv(config.table("first_episodes"))

    fig = plt.figure(figsize=(10.5, 10.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[3.0, 1.25, 1.45], hspace=0.40)
    ax_a = fig.add_subplot(gs[0])
    axes_b = [fig.add_subplot(c) for c in gs[1].subgridspec(1, 4, wspace=0.14)]
    ax_c, ax_d = (fig.add_subplot(c) for c in gs[2].subgridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.33))
    panel_traces(ax_a)
    panels_state(axes_b)
    panel_direction(ax_c, fish["direction"], tests[tests.figure == "Fig. 3C"])
    panel_duration(ax_d, fish["duration"], tests[tests.figure == "Fig. 3D"])
    for ax in (ax_c, ax_d):
        ax.set_ylim(0.5, 5.2)
    for ax, letter, x in ((ax_a, "A", -0.045), (axes_b[0], "B", -0.27), (ax_c, "C", -0.2), (ax_d, "D", -0.2)):
        ax.text(x, 1.02, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")
    fig.savefig(os.path.join(config.FIGURES_DIR, "figure_3.png"), dpi=200, bbox_inches="tight")
    insert_schematic("figure_3", schematic_box(fig, ax_a))
