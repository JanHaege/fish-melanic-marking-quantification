import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

import config
import significance_tests as T
import step3_phases_and_coupling as phases
from plot_style import COLOR, FALL_LINE, NAME, PHASE_FILL, RISE, raise_fonts, use_journal_fonts
from read_export import FPS

T_S = np.arange(1, config.TRACE_MAX_FRAMES + 1) / FPS
NON_DIRECTIONAL = dict(color="0.55", alpha=0.10, lw=0)
MIN_NON_DIRECTIONAL_S = 1.0
TITLE = dict(fontsize=13, fontweight="bold", color="0.1", va="baseline", ha="left")
LETTER = dict(fontsize=18, fontweight="bold", va="baseline", ha="left")


def gaps(found):
    outside = np.ones(len(T_S), bool)
    for _, a, b in found:
        outside[(T_S >= a) & (T_S <= b)] = False
    edges = np.diff(np.r_[False, outside, False].astype(int))
    spans = zip(T_S[np.flatnonzero(edges == 1)], T_S[np.flatnonzero(edges == -1) - 1])
    return [(a, b) for a, b in spans if b - a >= MIN_NON_DIRECTIONAL_S]


def panel_marking(fig, cell, marking, data, left, bottom):
    slope = phases.average_slope(data["level"])
    agree = phases.agreement(data["sign"], slope)
    mean, (low, high) = np.nanmean(agree, axis=0), phases.confidence_band(agree)
    found = phases.find_phases(slope)
    peak = np.percentile(np.abs(slope), 95)

    cell = cell.subgridspec(2, 1, height_ratios=[1.1, 1.3], hspace=0.16)
    ax_s = fig.add_subplot(cell[0])
    ax_a = fig.add_subplot(cell[1], sharex=ax_s)
    ax_s.axhline(0.0, color="0.5", lw=0.8)
    for share, color, ls, lw in ((phases.CORE, "0.35", ":", 1.1), (phases.EDGE, "0.6", (0, (2, 2)), 0.9)):
        for sign in (1, -1):
            ax_s.axhline(sign * share * peak, color=color, ls=ls, lw=lw)
    ax_s.plot(T_S, slope, color="0.15", lw=1.5)
    ax_a.axhline(0.5, color="darkred", lw=1.2, zorder=2)
    # Outside the directional phases the average has no direction: where its slope changes sign, agreement flips
    # around 0.5, so the curve is drawn thin and gray there and in the marking's color only inside the phases.
    inside = np.zeros(len(T_S), bool)
    for _, a, b in found:
        inside[(T_S >= a) & (T_S <= b)] = True
    ax_a.plot(T_S, mean, color="0.45", lw=0.9, zorder=2.5)
    ax_a.fill_between(T_S, low, high, where=inside, color=COLOR[marking], alpha=0.20, lw=0)
    ax_a.plot(T_S, np.where(inside, mean, np.nan), color=COLOR[marking], lw=2, zorder=3,
              path_effects=[pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()])
    for ax in (ax_s, ax_a):
        for sign, a, b in found:
            ax.axvspan(a, b, **PHASE_FILL["rise" if sign > 0 else "fall"])
        for a, b in gaps(found):
            ax.axvspan(a, b, **NON_DIRECTIONAL)
        ax.tick_params(labelsize=8.5)
        ax.yaxis.set_label_coords(-0.160, 0.5)
    ax_s.set_title(NAME[marking], color=COLOR[marking], fontsize=11, fontweight="bold", pad=9)
    ax_s.tick_params(labelbottom=False)
    ax_s.locator_params(axis="y", nbins=3)
    ax_a.set_xlim(0, 60)
    ax_a.set_ylim(min(0.4, np.floor(np.nanmin(low) * 20) / 20), 1.0)
    ax_a.set_yticks([0.5, 0.75, 1.0])
    ax_a.grid(True, axis="y", alpha=0.2)
    if left:
        ax_s.set_ylabel("Slope\n(s$^{-1}$)", fontsize=9.5)
        ax_a.set_ylabel("Agreement", fontsize=9.5)
    if bottom:
        ax_a.set_xlabel("Time after light onset (s)", fontsize=10)


def panel_fish(ax, tests):
    np.random.seed(1)
    above = blended_transform_factory(ax.transData, ax.transAxes)
    x, ticks, labels = 0.0, [], []
    for marking, d in tests.groupby("marking", sort=False):
        start = x
        for r in d.itertuples():
            color = RISE if r.phase == "rise" else FALL_LINE
            ax.boxplot(r.per_fish, positions=[x], widths=0.62, showfliers=False, medianprops=dict(color="black", lw=1.4),
                       boxprops=dict(color=color), whiskerprops=dict(color=color), capprops=dict(color=color))
            ax.scatter(x + np.random.uniform(-0.14, 0.14, len(r.per_fish)), r.per_fish, s=24, color=color, alpha=0.55,
                       zorder=3, edgecolor="black", linewidth=0.4)
            ax.text(x, 1.05, T.stars(r.p_holm), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ticks.append(x)
            labels.append(f"{r.phase.capitalize()}\n{r.a:.0f}–{r.b:.0f} s")
            x += 1.25
        ax.text((start + x - 1.25) / 2, 1.015, NAME[marking], ha="center", va="bottom", transform=above,
                color=COLOR[marking], fontsize=11, fontweight="bold")
        if marking != config.MARKINGS[-1]:
            ax.axvline(x - 0.175, color="black", lw=1.0, zorder=0)
        x += 0.9
    ax.axhline(0.5, color="darkred", lw=1.2, zorder=1)
    ax.axhline(1.0, color="black", lw=1.1, zorder=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlim(-0.75, x - 0.75)
    low = min(0.2, min(v.min() for v in tests.per_fish) - 0.04)
    ax.set_ylim(low, 1.2)
    ax.set_yticks([v for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if v >= low])
    ax.set_ylabel("Fish-level agreement", fontsize=10)
    ax.grid(True, axis="y", alpha=0.2)


def figure_4():
    use_journal_fonts()
    data = phases.load_phase_data()
    fig = plt.figure(figsize=(10.2, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.50)
    grid = gs[0].subgridspec(2, 2, hspace=0.42, wspace=0.16)
    for k, m in enumerate(config.MARKINGS):
        panel_marking(fig, grid[k], m, data[m], left=k % 2 == 0, bottom=k > 1)
    ax_b = fig.add_subplot(gs[1])
    panel_fish(ax_b, phases.fish_level_tests(data))

    fig.text(0.040, 0.984, "A", **LETTER)
    fig.text(0.068, 0.984, "Directional phases in the average slope and recording-level agreement over time", **TITLE)
    fill = lambda kind: dict(fc=PHASE_FILL[kind]["color"], alpha=PHASE_FILL[kind]["alpha"])
    key = fig.legend(handles=[Patch(label="Rise phase", **fill("rise")), Patch(label="Fall phase", **fill("fall")),
                              Patch(fc="0.55", alpha=0.3, label="Non-directional")],
                     loc="center left", bbox_to_anchor=(0.085, 0.962), ncol=3, frameon=False, fontsize=10,
                     handlelength=1.7, columnspacing=1.8, handletextpad=0.5)
    fig.add_artist(key)
    ax = fig.add_axes([0.67, 0.907, 0.30, 0.085], zorder=5)
    ax.imshow(plt.imread(config.FISH_SCHEMATIC))
    ax.axis("off")
    raise_fonts(fig)
    fig.tight_layout(rect=[0, 0.01, 1, 0.905])
    y = ax_b.get_position().y1 + 0.048
    fig.text(0.040, y, "B", **LETTER)
    fig.text(0.068, y, "Fish-level agreement per directional phase", **TITLE)
    fig.savefig(os.path.join(config.FIGURES_DIR, "figure_4.png"), dpi=200, bbox_inches="tight")
