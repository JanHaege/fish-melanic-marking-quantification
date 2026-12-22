import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from PIL import Image
from scipy import stats

import config
import significance_tests as T
from plot_style import COLOR, ENHANCING, FADING, LABEL_SIZE, NAME, draw_marking_boxes, short_name, use_journal_fonts
from read_export import FPS
from step1_traces import DEPTH_WINDOW, load_depth
from step2_change_episodes import load_episodes, per_fish

# Fig. S7: vertical movement
EXAMPLE = (4, "IEB00819", "rep2")
EXAMPLE_S = 10.0
BOX = dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9)


def change_between(table, depth, start, end):
    at = lambda e, f: depth.at[min(config.TRACE_MAX_FRAMES, max(1, f)), (e.day, e.fish_ID, e.repetition)]
    return np.array([at(e, b) - at(e, a) if (e.day, e.fish_ID, e.repetition) in depth else np.nan
                     for e, a, b in zip(table.itertuples(), start, end)])


def direction_by_height_change():
    depth = load_depth()
    raw, ref = (pd.read_csv(config.processed(n)) for n in ("episodes", "episodes_ref"))
    control = raw[raw.marking == "no_marking"]
    sets = [("uncorrected", control, change_between(control, depth, control.start_frame - 1, control.end_frame + 1))]
    for name, e in (("uncorrected", raw[raw.marking != "no_marking"]), ("corrected", ref)):
        sets.append((name, e, change_between(e, depth, e.start_frame, e.end_frame)))
    rows = []
    for name, e, change in sets:
        for m, d in e.assign(change=change).groupby("marking"):
            for label, inside in (("rose", d.change <= -config.MOVED_CM), ("steady", d.change.abs() < config.MOVED_CM), ("sank", d.change >= config.MOVED_CM)):
                rows.append(dict(traces=name, marking=m, height_change=label,
                                 share_enhancing=(d.direction[inside] == "enhancing").mean()))
    return pd.DataFrame(rows)


def onset_change():
    depth = load_depth()
    sink = (depth.loc[DEPTH_WINDOW + 1] - depth.loc[1]).rename("sink")
    traces = pd.read_csv(config.processed("frames"), usecols=config.KEYS + ["marking", "frame_nr_new", "value"])
    mean = lambda a, b: traces[traces.frame_nr_new.between(a, b)].groupby(config.KEYS + ["marking"]).value.mean()
    d = (mean(19, 23) - mean(2, 4)).rename("change").reset_index().merge(sink.reset_index(), on=config.KEYS)
    d["group"] = np.where(d.sink >= config.MOVED_CM, "sank", np.where(d.sink.abs() < config.MOVED_CM, "steady", ""))
    return d


def seconds(frames):
    return (np.asarray(frames) - 1) / FPS


def panel_depth(ax):
    recorded = pd.read_csv(config.processed("depth"))
    for _, d in recorded.groupby(config.KEYS):
        ax.plot(seconds(d.frame_nr_new), d.depth_cm, color="0.6", lw=0.3, alpha=0.25)
    fish = load_depth().T.groupby("fish_ID").mean().T
    n = fish.notna().sum(axis=1)
    ci = stats.t.ppf(0.975, n - 1) * fish.std(axis=1, ddof=1) / np.sqrt(n)
    mean = fish.mean(axis=1)
    ax.fill_between(seconds(fish.index), mean - ci, mean + ci, color="tab:red", alpha=0.3, lw=0)
    ax.plot(seconds(fish.index), mean, color="tab:red", lw=2)
    ax.set_xlim(0, 60)
    ax.set_ylim(7.0, 1.5)
    ax.set_xlabel("Time after light onset (s)")
    ax.set_ylabel("Depth below the aquarium rim (cm)")
    note = dict(transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.2))
    ax.text(0.97, 0.105, f"{recorded.groupby(config.KEYS).ngroups} recordings, {fish.shape[1]} fish", **note)
    ax.text(0.97, 0.04, "mean ± 95% CI", color="tab:red", **note)


def example_rows(name):
    return pd.read_csv(config.processed(name), index_col=config.KEYS).sort_index().loc[EXAMPLE]


def panel_example(top, bottom):
    d = example_rows("depth")
    top.plot(seconds(d.frame_nr_new), d.depth_cm, color="k", lw=1.4)
    top.invert_yaxis()
    top.set_ylabel("Depth (cm)", fontsize=9)
    top.tick_params(labelbottom=False)
    traces, first = example_rows("frames"), example_rows("episodes").set_index("marking")
    for m in ("no_marking", "bar", "stripe"):
        t = traces[traces.marking == m]
        x, y = seconds(t.frame_nr_new), (t.value_kalman - t.value_kalman.iloc[0]).to_numpy()
        inside = t.frame_nr_new.between(first.start_frame[m], first.end_frame[m]).to_numpy()
        bottom.plot(x, y, color=COLOR[m], lw=1.5, label=NAME[m])
        bottom.plot(x[inside], y[inside], color=COLOR[m], lw=5, alpha=0.45, solid_capstyle="butt")
    bottom.axhline(0, color="0.6", lw=0.7)
    bottom.plot([], [], color="0.3", lw=5, alpha=0.45, solid_capstyle="butt", label="First change episode")
    bottom.legend(fontsize=7, loc="upper left", frameon=False, ncol=2, borderaxespad=0.1)
    bottom.set_ylim(-6, 7)
    bottom.yaxis.set_major_locator(MultipleLocator(2))
    bottom.set_xlabel("Time after light onset (s)")
    bottom.set_ylabel("Change since onset\n(100 − L*)", fontsize=9)
    for ax in (top, bottom):
        ax.set_xlim(0, EXAMPLE_S)
    return d.depth_cm[d.frame_nr_new <= 31].max() - d.depth_cm[d.frame_nr_new <= 3].mean()


def panel_card(ax):
    card = pd.read_csv(os.path.join(config.INPUTS, "calibration", "grey_card_by_height.csv"))
    n = card["clip"].nunique()
    for i, (_, c) in enumerate(card.groupby("clip")):
        c = c.sort_values("height_cm")
        c = c[(c.height_cm > 0.3) & (c.height_cm < c.height_cm.max() - 0.6)]
        ax.plot(c.rel_pct.rolling(25, center=True, min_periods=3).mean(), c.height_cm, lw=1.3, color=plt.cm.viridis(i / (n - 1)))
    ax.axvline(0, color="0.5", lw=0.8)
    ax.set_xlabel("Pixel value relative\nto card median (%)")
    ax.set_ylabel("Height on card (cm)")
    ax.text(0.97, 0.97, f"18% gray card in water\n1 line = 1 calibration video\n({n} videos, 3 setups)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, bbox=BOX)


def panel_onset(ax):
    onset = onset_change()
    shown = {"no_marking": 0, "bar": 2.2, "stripe": 4.4}
    whiskers, labels = [], []
    for m, x in shown.items():
        for group, dx, face, edge in (("sank", -0.42, "white", COLOR[m]), ("steady", 0.42, "0.85", "0.45")):
            v = onset.change[(onset.marking == m) & (onset.group == group)].dropna()
            b = ax.boxplot(v, positions=[x + dx], widths=0.45, showfliers=False, patch_artist=True,
                           medianprops=dict(color="black", lw=1.6))
            b["boxes"][0].set(facecolor=face, edgecolor=edge, linewidth=1.6)
            whiskers += [w.get_ydata().min() for w in b["whiskers"]]
            top = max(w.get_ydata().max() for w in b["whiskers"])
            labels.append(top)
            ax.text(x + dx, top + 0.15, f"{v.median():+.1f}".replace("-", "−"), ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xticks(list(shown.values()), ["Flank\ncontrol", "Bars", "Stripe"], fontsize=9)
    ax.set_xlim(-0.95, 5.35)
    ax.set_ylim(min(whiskers) - 0.4, max(4.3, max(labels) + 1.3))
    ax.set_ylabel("Change over the first 2 s (100 − L*)")
    for group, label, face, edge in (("sank", "Fish sank ≥ 0.5 cm", "white", "0.3"),
                                     ("steady", f"Fish steady, < {config.MOVED_CM:g} cm", "0.85", "0.45")):
        d = onset[(onset.group == group) & (onset.marking == "bar")]
        ax.fill_between([], [], color=face, ec=edge, label=f"{label} ({len(d)} rec., {d.fish_ID.nunique()} fish)")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, borderaxespad=0.2)
    ax.text(1.03, 0.62, "Numbers: median", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)


def panel_height_change(ax):
    share = direction_by_height_change().set_index(["traces", "marking", "height_change"]).share_enhancing.sort_index()
    order = ["rose", "steady", "sank"]
    shown = ["no_marking"] + config.MARKINGS
    for i, m in enumerate(shown):
        for traces, line, face in (("uncorrected", "--", "white"), ("corrected", "-", COLOR[m])):
            if traces == "uncorrected" or m != "no_marking":
                y = share[traces, m].loc[order]
                ax.plot(4 * i + np.arange(3), y, line, color=COLOR[m], lw=1.2)
                ax.plot(4 * i + np.arange(3), y, "o", color=COLOR[m], mfc=face, mew=1.4, ms=5)
        ax.text(4 * i + 1, 1.15, short_name(m).replace("Flank control", "Flank\ncontrol"), ha="center",
                va="center", fontsize=8, color=COLOR[m], fontweight="bold")
    ax.set_xticks([4 * i + j for i in range(len(shown)) for j in range(3)], order * len(shown), fontsize=7, rotation=90)
    ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Vertical movement during the first change episode (≥ 0.5 cm)", fontsize=9)
    ax.set_ylabel("Share of first change episodes that enhance")
    ax.plot([], [], "o--", color="0.3", mfc="white", label="Uncorrected")
    ax.plot([], [], "o-", color="0.3", label="Corrected")
    ax.legend(fontsize=7, loc="upper center", frameon=False, ncol=2, borderaxespad=0.2, columnspacing=1.0)


def panel_thresholds(ax):
    """Check (iv), drawn like Fig. 3C: per-fish share of first change episodes that enhance on the uncorrected traces (U),
    on the uncorrected traces without the recordings with early vertical movement (U*) and on the corrected traces (C);
    stars = two-sided sign test against 0.5, Holm-corrected across markings within each version."""
    d = pd.read_csv(config.processed("movement_thresholds"))
    fish = pd.read_csv(config.processed("movement_thresholds_fish"))
    found = list(dict.fromkeys(d.version))
    versions = [found[1], found[2], found[0]]
    ax.axhspan(-0.04, 0.5, color=FADING, alpha=0.45, zorder=0)
    ax.axhspan(0.5, 1.04, color=ENHANCING, alpha=0.18, zorder=0)
    ax.axhline(0.5, color="0.6", lw=0.9, ls="--", zorder=1)
    rng, ticks = np.random.default_rng(0), []
    for k, m in enumerate(config.MARKINGS):
        for j, v in enumerate(versions):
            x = k * 3.6 + j
            y = fish[(fish.version == v) & (fish.marking == m)].share.dropna().to_numpy(float)
            box = ax.boxplot([y], positions=[x], widths=0.7, patch_artist=True, showfliers=False,
                             medianprops=dict(color="black", lw=1.5), whiskerprops=dict(color="dimgray", lw=1.0),
                             capprops=dict(color="dimgray", lw=1.0))["boxes"][0]
            box.set(facecolor=COLOR[m], alpha=0.32, edgecolor="dimgray")
            ax.scatter(x + rng.uniform(-0.2, 0.2, len(y)), y, s=9, color=COLOR[m], edgecolor="black", linewidth=0.3,
                       alpha=0.85, zorder=3)
            p = d[(d.version == v) & (d.marking == m)].p_holm.iloc[0]
            ax.text(x, 1.07, T.stars(p), ha="center", va="bottom", fontsize=7, fontweight="bold")
            ticks.append((x, ["U", "U*", "C"][j]))
        ax.text(k * 3.6 + 1, 1.2, NAME[m], ha="center", va="bottom", fontsize=8, color=COLOR[m], fontweight="bold")
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
    ax.set_xlim(-0.7, 3 * 3.6 + 2.7)
    ax.set_ylim(-0.04, 1.36)
    ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    ax.set_ylabel("Fraction of recordings with a first\nchange episode that enhance")
    n = d.groupby("version", sort=False).n_recordings.first()
    ax.set_xlabel(f"U, uncorrected ({n[versions[0]]} recordings); U*, uncorrected without\nearly vertical movement "
                  f"({n[versions[1]]}); C, corrected ({n[versions[2]]})", fontsize=8)


def figure_S7():
    use_journal_fonts()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig = plt.figure(figsize=(12, 14))
    gs = fig.add_gridspec(3, 12, height_ratios=[1.05, 1, 1], hspace=0.62, wspace=2.2)
    a = fig.add_subplot(gs[0, 0:5])
    b, b_low = (fig.add_subplot(c) for c in gs[0, 6:12].subgridspec(2, 1, height_ratios=[0.45, 1.3], hspace=0.10))
    c, d, e, f = (fig.add_subplot(gs[cell]) for cell in (np.s_[1, 0:4], np.s_[1, 5:10], np.s_[2, 0:6], np.s_[2, 7:12]))
    panel_depth(a)
    sank = panel_example(b, b_low)
    panel_card(c)
    panel_onset(d)
    panel_height_change(e)
    panel_thresholds(f)
    p = f.get_position()
    f.set_position([p.x0 + 0.03, p.y0, p.width + 0.07, p.height])
    fig.canvas.draw()
    for ax, dy, title in ((a, 0.025, "A  Fish sink at light onset"), (b, 0.025, f"B  Example: a fish sinking {sank:.1f} cm"),
                          (c, 0.03, "C  Brighter light near the floor"),
                          (d, 0.03, "D  All regions pale alike when the fish sinks"),
                          (e, 0.02, "E  The correction removes the effect of vertical movement"),
                          (f, 0.02, "F  Direction with and without the correction")):
        p = ax.get_position()
        fig.text(p.x0, p.y1 + dy, title, fontsize=11, fontweight="bold", ha="left", va="bottom")
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S7.png"), dpi=300, bbox_inches="tight")


# Fig. S8: the paling floor
FLOOR_INPUTS = os.path.join(config.INPUTS, "paling_floor")
MAX_DIFFERENCE = 4
FLOOR_COLOR = "#B00020"
PHOTOS = [("Female, flank pale", "IEB00826_pale"), ("Female, flank enhanced", "IEB00826_enhanced"),
          ("Male, flank pale", "IEB00813_pale"), ("Male, flank enhanced", "IEB00813_enhanced")]
MIN_FISH = 5
DASHES = (0, (2, 1.2))


def load_floor_frames():
    s = pd.read_csv(os.path.join(FLOOR_INPUTS, "searches.csv"))
    s["gap"] = (s.light - s.dark) * s.g2f
    s = s[s.gap.abs() >= 1e-9]
    return pd.read_csv(os.path.join(FLOOR_INPUTS, "frames.csv")).merge(
        s.groupby(["video", "frame"]).gap.median().reset_index(), on=["video", "frame"])


def paling_floor(frames):
    return float(frames.gap[frames.between < MAX_DIFFERENCE].median())


def picture(name):
    return np.asarray(Image.open(os.path.join(FLOOR_INPUTS, name + ".png")).convert("RGB"))


def panel_photos(axes):
    photos = [picture(name) for _, name in PHOTOS]
    aspect = float(np.median([p.shape[1] / p.shape[0] for p in photos]))
    for ax, (label, _), p in zip(axes, PHOTOS, photos):
        h, w = p.shape[:2]
        W = max(w, int(round(aspect * h)))
        H = max(h, int(round(W / aspect)))
        canvas = np.full((H, W, 3), 245, np.uint8)
        canvas[(H - h) // 2:(H - h) // 2 + h, :w] = p
        ax.imshow(canvas)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("0.7")
            s.set_linewidth(0.8)
        ax.text(0.5, -0.03, label, transform=ax.transAxes, ha="center", va="top", fontsize=10, fontweight="bold", color="0.1")


def panel_search(ax, state, title):
    img = picture(state)
    ax.imshow(img)
    boxes = pd.read_csv(os.path.join(FLOOR_INPUTS, "example_searches.csv"))
    for r in boxes[boxes.state == state].itertuples():
        color = COLOR[r.type]
        dark = (r.d_x0, r.d_y0), r.d_x1 - r.d_x0, r.d_y1 - r.d_y0
        if r.type != "no_marking":
            ax.add_patch(Rectangle(*dark, fill=False, ec=color, lw=1.0, alpha=0.8))
            continue
        for area in r.zone.split("|"):
            x, y = np.array([[float(v) for v in p.split()] for p in area.split(";")]).T
            ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color=color, lw=0.9, ls=":", alpha=0.9)
        ax.add_patch(Rectangle(*dark, fill=False, ec="0.15", lw=1.6, ls=DASHES))
        ax.add_patch(Rectangle((r.l_x0, r.l_y0), r.l_x1 - r.l_x0, r.l_y1 - r.l_y0, fill=False, ec=color, lw=2.2))
        gap = (r.light - r.dark) * r.g2f
        below = (r.d_y0 + r.d_y1) / 2 > img.shape[0] * 0.55
        ax.text((r.d_x0 + r.d_x1) / 2, max(r.d_y1, r.l_y1) + 3 if below else min(r.d_y0, r.l_y0) - 3,
                f"{gap:.1f}" if abs(gap) >= 1e-9 else "–", color=color, fontsize=6.8, ha="center",
                va="top" if below else "bottom", fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, -0.035, title, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color="0.15")


def search_key(fig, cell):
    note, fish, key = (fig.add_subplot(c) for c in cell.subgridspec(3, 1, height_ratios=[0.62, 0.72, 1.0], hspace=0.02))
    for ax in (note, fish, key):
        ax.axis("off")
    fish.imshow(plt.imread(config.FISH_SCHEMATIC))
    fish.set_anchor("C")
    green = COLOR["no_marking"]
    key.legend(handles=[
        Patch(fc="none", ec=COLOR["stripe"], lw=1.0, label="Stripe ROI"), Patch(fc="none", ec=COLOR["bar"], lw=1.0, label="Bar ROI"),
        Patch(fc="none", ec=green, lw=2.2, label="Flank control: scored\n(light-seeking) ROI"),
        Line2D([0], [0], color="0.15", lw=1.6, ls=DASHES, label="Dark-seeking ROI,\nsame search area"),
        Line2D([0], [0], color=green, lw=0.9, ls=":", label="Flank-control\nsearch area")],
        fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.6, labelspacing=0.4,
        borderaxespad=0.0)
    note.text(0.5, 0.05, "Numbers: flank control,\ndark − light ROI; male in A", transform=note.transAxes, ha="center",
              va="bottom", fontsize=7.4, linespacing=1.15, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=0.9))


def panel_contrast(ax, frames, marking, name):
    d = frames.assign(x=frames[marking + "_int"], contrast=frames[marking + "_int"] - frames.ctrl_int).dropna(subset=["x", "ctrl_int"])
    bins = pd.cut(d.x, np.arange(np.floor(d.x.min()), np.ceil(d.x.max()) + 2, 2))
    fish = d.groupby([bins.rename("bin"), "fish"], observed=True)[["x", "contrast", "gap"]].median().groupby("bin", observed=True)
    b = fish.median()[fish.size() >= MIN_FISH]
    floor = paling_floor(frames)
    ax.plot(b.x, b.contrast, "o-", color=COLOR[marking], label=f"{name}: contrast above the flank control")
    ax.plot(b.x, b.gap, "^-", color=COLOR["no_marking"], label="Flank control: dark − light ROI (the floor)")
    ax.axhline(floor, color=FLOOR_COLOR, ls=":", lw=1.4)
    ax.text(0.97, 0.035, f"Floor ≈ {floor:.1f}", transform=ax.transAxes, color=FLOOR_COLOR, fontsize=8.5, ha="right",
            va="bottom", fontweight="bold")
    ax.set_xlabel(f"{name} intensity (100 − L*)", fontsize=9)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(5))
        axis.set_major_formatter(FormatStrFormatter("%d"))
    ax.text(0.03, 0.66, f"Per 2-unit bin: median per fish,\nthen over fish (>= {MIN_FISH} fish)\n{frames.video.nunique()} "
                        f"recordings, {frames.fish.nunique()} fish", transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
            linespacing=1.15, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=0.9))


def figure_S8():
    fig = plt.figure(figsize=(10.2, 8.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.36, 0.78, 0.88], hspace=0.24)
    photos = [fig.add_subplot(c) for c in gs[0].subgridspec(1, 4, wspace=0.03)]
    panel_photos(photos)

    row = gs[1].subgridspec(1, 3, width_ratios=[1, 0.72, 1], wspace=0.04)
    pale, enhanced = fig.add_subplot(row[0]), fig.add_subplot(row[2])
    search_key(fig, row[1])
    panel_search(pale, "pale", "Flank pale")
    panel_search(enhanced, "enhanced", "Flank enhanced")
    pale.set_anchor("W")
    enhanced.set_anchor("E")

    row = gs[2].subgridspec(1, 2, wspace=0.13)
    stripe = fig.add_subplot(row[0])
    bars = fig.add_subplot(row[1], sharey=stripe)
    frames = load_floor_frames()
    panel_contrast(stripe, frames, "stripe", "Stripe")
    panel_contrast(bars, frames, "bar", "Bars")
    stripe.set_ylim(-1.5, 35)
    stripe.set_ylabel("Difference in marking intensity", fontsize=9)
    plt.setp(bars.get_yticklabels(), visible=False)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.07)
    fig.canvas.draw()
    for ax, letter, title, size in (
            (photos[0], "A", "Two fish with the flank pale and with the flank markings enhanced", 14),
            (pale, "B", "Flank control: dark- and light-seeking ROIs in the same search areas", 14),
            (stripe, "C", "Marking contrast and the flank control's dark − light ROI difference", 13)):
        p = ax.get_position()
        fig.text(p.x0, p.y1 + 0.012, letter, fontsize=14, fontweight="bold", va="bottom")
        fig.text(p.x0 + 0.026, p.y1 + 0.012, title, fontsize=size, fontweight="bold", va="bottom", color="0.2")
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S8.png"), dpi=200)


# Fig. S9: the onset of the first change episode
ZOOM_S = 4


def figure_S9():
    use_journal_fonts()
    onset = per_fish(load_episodes("episodes_ref"))["onset"]
    pairs = pd.read_csv(config.table("first_episodes"))
    pairs = pairs[(pairs.figure == "Fig. S9") & pairs.test.str.startswith("Wilcoxon") & (pairs.p_holm < 0.05)]
    right = float(np.ceil(onset.max().max()))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw=dict(wspace=0.14))
    for ax, xlim, ticks, letter, title, x in (
            (axes[0], (0, right * (1.1 + 0.08 * len(pairs))), np.arange(0, right + 1e-9, 5), "A",
             "Onset of first change episode", -0.2),
            (axes[1], (0, ZOOM_S), np.arange(0, ZOOM_S + 1), "B", f"Zoom on the first {ZOOM_S} s", -0.07)):
        draw_marking_boxes(ax, onset, xlim, "Time after light onset (s)", title)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.45, 4.6)
        ax.set_xticks(ticks)
        ax.text(x, 1.02, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")
    axes[0].axvspan(0, ZOOM_S, color="0.88", zorder=0)
    axes[1].set_yticklabels([])
    axes[1].set_facecolor("0.97")
    row = {T.NAME[m]: y for m, y in zip(config.MARKINGS, (4, 3, 2, 1))}
    for i, r in enumerate(pairs.itertuples()):
        x, a, b = right * (1.05 + 0.08 * i), row[r.group_a], row[r.group_b]
        axes[0].plot([x - 0.012 * right, x, x, x - 0.012 * right], [a, a, b, b], color="black", lw=0.9)
        axes[0].text(x + 0.008 * right, (a + b) / 2, T.stars(r.p_holm), ha="left", va="center",
                     fontsize=LABEL_SIZE - 2, fontweight="bold")
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S9.png"), dpi=300, bbox_inches="tight")


# Fig. S11: the atypical fish
CASES = [("IEB00810", "stripe", "A  Individual without\nstripe enhancement"),
         ("IEB00811", "bar", "B  Individual without\nfading of the bars"),
         ("IEB00826", "eyebar", "C  Individual with lachrymal\nstripe exclusively fading")]
SECONDS = config.TRACE_MAX_FRAMES // int(FPS)
MIN_BIN_FRAMES = 3


def trajectories():
    traces = pd.read_csv(config.processed("frames_ref"))
    control = traces[traces.marking == "no_marking"].groupby(config.KEYS).value_kalman.mean().rename("control")
    d = traces.join(control, on=config.KEYS, how="inner")
    d = d.assign(contrast=d.value_kalman - d.control, second=((d.frame_nr_new // FPS).clip(upper=SECONDS - 1)).astype(int))
    by = d.groupby(["marking"] + config.KEYS + ["second"]).contrast
    complete = (by.size().unstack() >= MIN_BIN_FRAMES).reindex(columns=range(SECONDS), fill_value=False).all(axis=1)
    return by.mean().unstack()[complete]


def figure_S11():
    use_journal_fonts()
    data = trajectories()
    t = np.arange(SECONDS)
    fig = plt.figure(figsize=(10.8, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.50, 1.0], left=0.055, right=0.985, top=0.93, bottom=0.11, wspace=0.30,
                          hspace=0.08)
    for j, (fish_ID, marking, title) in enumerate(CASES):
        d = data.loc[marking]
        own = d.xs(fish_ID, level="fish_ID")
        per_fish = [v.to_numpy().mean(0) for _, v in d.groupby("fish_ID")]
        mean, population = own.to_numpy().mean(0), np.mean(per_fish, axis=0)
        color = COLOR[marking]

        ax = fig.add_subplot(gs[0, j])
        ax.axis("off")
        ax.set_anchor("N")
        ax.imshow(Image.open(os.path.join(config.INPUTS, "fish_photos", fish_ID + ".png")).convert("RGB"))
        ax.set_title(title, fontsize=12.5, fontweight="bold", color=color, loc="left", pad=10)

        ax = fig.add_subplot(gs[1, j])
        for v in own.to_numpy():
            ax.plot(t, v, color=color, alpha=0.34, lw=1.0, zorder=2)
        ax.plot(t, mean, color=color, lw=3.4, zorder=4)
        ax.plot(t, population, color="0.30", lw=2.2, ls="--", zorder=3)
        ax.set_xlabel("Time after light onset (s)", fontsize=11)
        ax.set_ylabel(f"{NAME[marking]} contrast (100 − L*)", fontsize=11)
        ax.set_xlim(0, SECONDS)
        ax.set_xticks([0, 20, 40, 60])
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.22)
        low, high = min(own.min().min(), population.min()), max(own.max().max(), population.max())
        ax.set_ylim(low - (high - low) * 0.06, high + (high - low) * 0.46)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))
        if j == 0:
            ax.legend(handles=[Line2D([0], [0], color="0.45", alpha=0.6, lw=1.2, label="Single recordings"),
                               Line2D([0], [0], color="0.45", lw=3.4, label="Fish mean"),
                               Line2D([0], [0], color="0.30", lw=2.2, ls="--", label=f"Population mean ({len(per_fish)} fish)")],
                      loc="upper left", fontsize=9.5, frameon=False, handlelength=1.8, borderaxespad=0.4, labelspacing=0.3)
        days = own.index.get_level_values("day").nunique()
        ax.text(0.5, 1.025, f"{len(own)} recordings, {days} days", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9, color="0.25", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6"))
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S11.png"), dpi=200, facecolor="white",
                bbox_inches="tight")
