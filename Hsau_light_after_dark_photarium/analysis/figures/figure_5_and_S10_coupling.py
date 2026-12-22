import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

import config
import significance_tests as T
import step3_phases_and_coupling as C
from plot_style import COLOR, FALL_LINE, NAME, PHASE_FILL, RISE, raise_fonts, use_journal_fonts

TITLE = dict(fontsize=13.5, fontweight="bold", color="0.1", va="baseline", ha="left")
LETTER = dict(fontsize=18, fontweight="bold", va="baseline", ha="left")


def pair_label(ax, x, y, pair, size, coords, align):
    a, b = pair
    parts = [TextArea(text, textprops=dict(color=color, fontsize=size, fontweight="bold"))
             for text, color in ((NAME[a], COLOR[a]), ("  –  ", "0.15"), (NAME[b], COLOR[b]))]
    ax.add_artist(AnnotationBbox(HPacker(children=parts, align="center", pad=0, sep=0), (x, y), xycoords=coords,
                                 frameon=False, box_alignment=align, pad=0, annotation_clip=False))


def panel_pair(fig, cell, pair, average, curves, phases, left):
    cell = cell.subgridspec(2, 1, height_ratios=[1.2, 1.0], hspace=0.22)
    ax = fig.add_subplot(cell[0])
    twin = ax.twinx()
    ax_c = fig.add_subplot(cell[1], sharex=ax)
    for p in phases.itertuples():
        for x in (ax, ax_c):
            x.axvspan(p.a, p.b, zorder=0, **PHASE_FILL[p.phase])
    for x, marking in ((ax, pair[0]), (twin, pair[1])):
        x.plot(C.TIME, average[marking], color=COLOR[marking], lw=2.0, zorder=3)
        x.tick_params(axis="y", colors=[0.68 * v for v in mcolors.to_rgb(COLOR[marking])], labelsize=9.5)
        x.spines["left"].set_color(COLOR[pair[0]])
        x.spines["right"].set_color(COLOR[pair[1]])
        x.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        for label in x.get_yticklabels():
            label.set_fontweight("bold")
    ax.tick_params(labelbottom=False)
    pair_label(ax, 0.5, 1.12, pair, 12.5, "axes fraction", (0.5, 0.5))
    mean, low, high = C.mean_curve(curves)
    ax_c.axhline(0, color="darkred", lw=1.2, zorder=1)
    ax_c.fill_between(C.TIME, low, high, color="0.35", alpha=0.18, lw=0, zorder=2)
    ax_c.plot(C.TIME, mean, color="0.1", lw=1.8, zorder=3)
    ax_c.set_ylim(-1.0, 1.0)
    ax_c.set_xlim(0, 60)
    ax_c.set_yticks([-1, -0.5, 0, 0.5, 1.0])
    ax_c.tick_params(labelsize=8.5)
    ax_c.set_xlabel("Time after light onset (s)", fontsize=10)
    if left:
        ax.set_ylabel("Anchored\nmarking intensity\n(100 − L*)", fontsize=10)
        ax_c.set_ylabel("Coupling\n(concordance $\\rho_c$)", fontsize=10)
        for x in (ax, ax_c):
            x.yaxis.set_label_coords(-0.27, 0.5)


def panel_fish(ax, pairs, tests):
    np.random.seed(1)
    ax.axhline(0, color="darkred", lw=1.2, zorder=1)
    x, ticks, labels, colors = 0.0, [], [], []
    for pair in pairs:
        start = x
        for r in tests[(tests.a_marking == pair[0]) & (tests.b_marking == pair[1])].itertuples():
            color = RISE if r.phase == "rise" else FALL_LINE
            ax.boxplot(r.per_fish, positions=[x], widths=0.62, showfliers=False, medianprops=dict(color="black", lw=1.4),
                       boxprops=dict(color=color, lw=1.3), whiskerprops=dict(color=color), capprops=dict(color=color))
            ax.scatter(x + np.random.uniform(-0.13, 0.13, len(r.per_fish)), r.per_fish, s=24, color=color, alpha=0.55,
                       zorder=3, edgecolor="black", linewidth=0.4)
            stars = T.stars(r.p_holm)
            ax.text(x, 1.11 if "*" in stars else 1.16, stars, ha="center", va="center", fontsize=11, fontweight="bold",
                    zorder=6)
            ticks.append(x)
            labels.append(f"{r.phase.capitalize()}\n{r.a:.0f}–{r.b:.0f} s")
            colors.append(color)
            x += 1.15
        pair_label(ax, (start + x - 1.15) / 2, 1.015, pair, 11.5, ("data", "axes fraction"), (0.5, 0.0))
        if pair != pairs[-1]:
            ax.axvline(x - 0.2, color="black", lw=1.1, zorder=4)
        x += 0.9
    ax.axhline(1.0, color="black", lw=1.3, zorder=5)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9)
    for label, color in zip(ax.get_xticklabels(), colors):
        label.set_color(color)
    ax.set_xlim(-0.6, x - 0.9)
    ax.set_ylim(-1.0, 1.32)
    ax.set_yticks([-1.0, -0.5, 0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Coupling per fish (concordance $\\rho_c$)", fontsize=11.5)
    ax.grid(True, axis="y", alpha=0.2)


def draw(name, pairs, average, curves, tests):
    fig = plt.figure(figsize=(10.8, 8.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.58)
    windows = C.phase_windows()
    for k, (pair, cell) in enumerate(zip(pairs, gs[0].subgridspec(1, 3, wspace=0.50))):
        panel_pair(fig, cell, pair, average, curves[pair], windows[pair], left=k == 0)
    ax_b = fig.add_subplot(gs[1])
    panel_fish(ax_b, pairs, tests)

    fig.text(0.033, 0.968, "A", **LETTER)
    fig.text(0.056, 0.968, "Between-marking coupling over time", **TITLE)
    fill = lambda kind: dict(fc=PHASE_FILL[kind]["color"], alpha=PHASE_FILL[kind]["alpha"])
    fig.legend(handles=[Line2D([0], [0], color="0.1", lw=2.0, label="Coupling (mean ± 95% CI)"),
                        Patch(label="Rise phase", **fill("rise")), Patch(label="Fall phase", **fill("fall"))],
               loc="upper left", bbox_to_anchor=(0.066, 0.962), ncol=4, frameon=False, fontsize=10.5, handlelength=1.9,
               columnspacing=2.0)
    ax = fig.add_axes([0.735, 0.918, 0.275, 0.098])
    ax.imshow(plt.imread(config.FISH_SCHEMATIC))
    ax.axis("off")
    raise_fonts(fig)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    y = ax_b.get_position().y1 + 0.052
    fig.text(0.033, y, "B", **LETTER)
    fig.text(0.056, y, "Fish-level coupling within directional phases", **TITLE)
    fig.savefig(os.path.join(config.FIGURES_DIR, name + ".png"), dpi=190, bbox_inches="tight")


def figure_5_and_S10():
    use_journal_fonts()
    recordings, average = C.load_coupling_data()
    curves = C.coupling_curves(recordings, average)
    tests = C.coupling_tests(curves)
    draw("figure_5", C.MAIN_PAIRS, average, curves, tests)
    draw("supplementary_figure_S10", [p for p in C.PAIRS if p not in C.MAIN_PAIRS], average, curves, tests)
