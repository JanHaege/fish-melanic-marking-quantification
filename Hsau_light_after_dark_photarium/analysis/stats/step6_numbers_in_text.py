"""Numbers quoted in the text that are not in Table S2 or a figure -> tables/numbers_in_text.csv"""
import os

import numpy as np
import pandas as pd
from scipy import stats

import config
import read_export as export
from figures_S1_to_S6 import calibration, reference_levels
from figures_S7_to_S11 import CASES, change_between, onset_change, trajectories
from read_export import BLACK_L, FILLED, FPS, WHITE_L, Y_MAX, Y_MIN
from significance_tests import NAME
from step1_traces import (DEPTH_WINDOW, still_recordings, clean_side, high_movement_recordings, iris_differences, load_depth,
                          load_iris_parts, standardise)
from step2_change_episodes import load_episodes, per_fish
from step3_phases_and_coupling import (CORE, EDGE, WINDOW_S, agreement, average_slope, coupling_curves,
                                       load_coupling_data, load_phase_data)
from step5_sensitivity import FOLDER

UNIT = "100 - L*"
TO_UNITS = (Y_MAX - Y_MIN) / 100
FLANK = ["stripe", "bar"]
FACE = ["eyebar", "eye"]
SMALL = config.PALING_FLOOR
ROWS = []


def add(where, number, value, unit, how):
    """value: one number, or a Series with one number per group (one row each)."""
    if isinstance(value, pd.Series):
        for group, v in value.items():
            add(where, f"{number}, {NAME.get(group, group)}", v, unit, how)
    else:
        ROWS.append(dict(where_in_text=where, number=number, value=float(value), unit=unit, how_computed=how))


def add_range(where, number, values, unit, how):
    add(where, number + ", lowest", np.min(values), unit, how)
    add(where, number + ", highest", np.max(values), unit, how)


def percent(x):
    return 100 * x.mean()


def keypoints():
    where = "SI: gap filling and shape model"
    names = [f"k{k:02d}" for k in range(1, 14)]
    d = export.keypoints(["light", "crop"] + [f"{k}_{c}" for k in names for c in ("src", "fill")])
    source, distance = d[[k + "_src" for k in names]].to_numpy(), d[[k + "_fill" for k in names]].abs().to_numpy()
    placed = pd.notna(source)
    for name, label in (("copy", "copied"), ("lk", "tracked")):
        is_fill = source == name
        add(where, f"keypoint positions {label}", percent(is_fill[placed]), "%", "share of all keypoint positions")
        add(where, f"keypoints {label}, from the neighbouring frame", percent(distance[is_fill] == 1), "%",
            "share of these positions whose detection was 1 frame away")
        add(where, f"keypoints {label}, farthest detection", np.max(distance[is_fill]), "frames", "maximum")
    add(where, "frames with a keypoint from the shape model", percent((source == "procrustes").any(axis=1)), "%",
        "share of all frames")
    add(where, "light frames with a filled keypoint",
        percent(np.isin(source, FILLED).any(axis=1)[d.light.astype(bool)]), "%",
        "copied, tracked or shape model; share of the light frames")
    made = ~d.crop.isin(["no_keypoints", "missing_keypoints"])
    add("SI: crops", "flank crops not scored", percent(~d.crop[made].isin(["regular", "predicted"])), "%",
        "share of the flank crops")


def flank_boxes():
    """Boxes left out for their position, and how much neighbouring flank-control boxes of a row differ."""
    counts, differences = [], []
    for path, _ in export.recordings():
        rois = export.read(path, "rois", usecols=["frame", "type", "field", "grid", "x0", "mean", "pos_flag"])
        frames = export.read(path, "frames", usecols=["frame", "light", "white_up", "black_up"])
        rear, lower = rois.pos_flag == "rear_strip", (rois.type == "no_marking") & rois.grid.str.endswith("r-3")
        stripe = rois.type == "stripe"
        counts.append(dict(frames=rois.frame.nunique(), front=rois.frame[rois.pos_flag == "front_field"].nunique(),
                           lower=lower.sum(), lower_rear=(lower & rear).sum(),
                           stripe=stripe.sum(), stripe_rear=(stripe & rear).sum()))
        lit = frames[frames.light.astype(bool)]
        scale = (Y_MAX - Y_MIN) / (lit.white_up.mean() - lit.black_up.mean())
        rois = rois[rois.pos_flag.isna() & rois.frame.isin(lit.frame[::5])].sort_values("x0")
        control, scored = rois[rois.type == "no_marking"], rois[rois.type.isin(FLANK + ["no_marking"])]
        means = scored.groupby(["frame", "type"])["mean"].mean().unstack()
        step = control.groupby(["frame", "grid"])["mean"].diff().abs().groupby(control.frame).median()
        differences.append(pd.DataFrame(dict(control=step, markings=means.max(axis=1) - means.min(axis=1))) * scale)
    n, d = pd.DataFrame(counts).sum(), pd.concat(differences).dropna()
    where = "SI: ROIs left out by position"
    add(where, "frames without the front-most bar field", 100 * n.front / n.frames, "%",
        "share of the frames with ROIs")
    add(where, "lower flank-control ROIs behind the anal-fin line", 100 * n.lower_rear / n.lower, "%",
        "share of all these ROIs")
    add(where, "stripe ROIs behind the anal-fin line", 100 * n.stripe_rear / n.stripe, "%", "share of all these ROIs")
    where = "SI: validation, paling floor"
    how = "difference in the same row and frame; median per frame, then over every fifth light frame"
    add(where, "neighbouring flank-control ROIs, all frames", d.control.median(), UNIT, how)
    add(where, "neighbouring flank-control ROIs, flank pale", d.control[d.markings < 5].median(), UNIT,
        how + "; stripe, bars and flank control within 5 units")


def sides_combined():
    where = "Methods: stage 6; SI: outlier removal and side combination"
    qc = pd.read_csv(config.processed("side_qc"))
    rates = 100 * pd.concat([qc.outlier_rate_left, qc.outlier_rate_right]).dropna()
    both = qc.outlier_rate_left.notna() & qc.outlier_rate_right.notna()
    for q, name in ((0.5, "median"), (0.25, "lower quartile"), (0.75, "upper quartile")):
        add(where, f"outliers replaced, {name}", rates.quantile(q), "%", "share of frames per camera side and trace")
    add(where, "offset between the sides", qc.global_offset[both].abs().median() * TO_UNITS, UNIT,
        "median over all traces, absolute")
    add(where, "recordings with one camera side", (~both).groupby([qc[k] for k in config.KEYS]).all().sum(),
        "recordings", "count")


def agreement_of_sides(values):
    where = "SI: outlier removal and side combination"
    rows, n_one_side, n_all = [], 0, 0
    for _, d in values.groupby(config.KEYS):
        for m in config.MARKINGS:
            left, right = (d[d.side == s].set_index("frame_nr_new")[m].sort_index().dropna() for s in ("left", "right"))
            if min(len(left), len(right)) < 5:
                continue
            left, right = (clean_side(v, config.OUTLIER_MIN_DEV_UNITS / TO_UNITS)["clean"] for v in (left, right))
            both = pd.concat([left, right], axis=1)
            n_all, n_one_side = n_all + len(both), n_one_side + both.isna().any(axis=1).sum()
            both = both.dropna()
            n = max(3, round(0.15 * len(both)))
            change = (both.iloc[-n:].median() - both.iloc[:n].median()).abs().max() * TO_UNITS
            rows.append(dict(marking=m, r=both.iloc[:, 0].corr(both.iloc[:, 1]), change=change))
    add(where, "frames scored on one side only", 100 * n_one_side / n_all, "%",
        "recordings with two sides, four markings")
    d = pd.DataFrame(rows)
    how = "Pearson over time, median over recordings; lowest and highest of the markings"
    add_range(where, "left against right side", d.groupby("marking").r.median(), "r", how)
    add_range(where, "left against right side, change of at least 10 units",
              d[d.change >= 10].groupby("marking").r.median(), "r", how + "; change = last minus first 15% of frames")


def references(lit):
    where = "SI: validation, reference cards"
    levels = reference_levels(lit)
    add(where, "videos with reference cards", len(levels), "videos", "camera sides of a fish on one day")
    for card in ("white", "black"):
        by = levels.groupby("camera")[card]
        add(where, f"{card} card, coefficient of variation", (100 * by.std() / by.mean()).max(), "%",
            "highest of the six cameras")
        add(where, f"{card} card, difference between cameras", np.ptp(by.mean()), "gray levels",
            "highest minus lowest camera mean")
    cards = export.keypoints(["grey_up", "white_up", "black_up"]).rename(columns={"frame": "frame_nr"})
    cards = lit[["day", "video_ID", "frame_nr", "fish_ID", "side"]].merge(cards, on=["day", "video_ID", "frame_nr"])
    c = cards.groupby(["fish_ID", "day", "side"])[["grey_up", "white_up", "black_up"]].mean()
    gray = BLACK_L + (c.grey_up - c.black_up) / (c.white_up - c.black_up) * (WHITE_L - BLACK_L)
    gray = gray.groupby(["fish_ID", "day"]).mean()
    how = "L* of the gray card between the white and the black card; mean of the sides per fish and day"
    add(where, "gray card, mean", gray.mean(), "L*", how)
    add(where, "gray card, s.d.", gray.std(), "L*", how)
    add(where, "gray card, fish x days", len(gray), "sessions", "count")
    patches, _ = calibration()
    mean = patches.groupby(["unit", "patch_index"])[["l_star", "value"]].mean()
    r2 = [stats.linregress(p.l_star, p.value).rvalue**2 for _, p in mean.groupby("unit")]
    add(where, "ColorChecker videos used", patches.video_ID.nunique(), "videos", "count")
    add(where, "linearity of the cameras", min(r2), "R²", "mean per patch and camera; lowest of the six cameras")
    cards = pd.read_csv(os.path.join(config.INPUTS, "calibration", "reference_patches.csv"))
    card = cards.groupby("video_ID").grey_up_avg.mean()
    gray = []
    for _, p in patches.groupby("unit"):
        fit = stats.linregress(p.value, p.l_star)
        gray.append(fit.intercept + fit.slope * card[p.video_ID.unique()])
    gray = pd.concat(gray)
    how = "gray card read with the camera's ColorChecker fit, per video"
    add(where, "gray card in the ColorChecker videos, mean", gray.mean(), "L*", how)
    add(where, "gray card in the ColorChecker videos, s.d.", gray.std(), "L*", how)


def hand_measured():
    r = pd.read_csv(os.path.join(config.INPUTS, "dorsolateral_stripe.csv")).r_midlateral
    how = "Pearson over time in boxes placed by hand, inputs/dorsolateral_stripe.csv"
    add("SI: ROIs", "dorsolateral against mid-lateral stripe, median", r.median(), "r", how)
    add_range("SI: ROIs", "dorsolateral against mid-lateral stripe", r, "r", how)
    card = pd.read_csv(os.path.join(config.INPUTS, "calibration", "grey_card_summary.csv"))
    where, how = "SI: vertical position", "gray card in the water, 4 clips, inputs/calibration/grey_card_summary.csv"
    add_range(where, "height of the brighter lower part", card.line_height_cm, "cm", how)
    add_range(where, "lowest centimeter against the top", card.lowest_vs_top_pct, "% brighter", how)


def flank_control(values, traces):
    where = "Methods and SI: validation, flank control"
    side = values.groupby(["day", "fish_ID", "repetition", "side"]).no_marking.median().rename("level").reset_index()
    setup = [dict(day=m["day"], fish_ID=m["fish"], repetition=m["rep"], side=m["side"], setup=m["pi"])
             for _, m in export.recordings()]
    side = side.merge(pd.DataFrame(setup), on=["day", "fish_ID", "repetition", "side"])
    how = "s.d. of the mean level per "
    add(where, "difference between cameras",
        side.groupby(["setup", "side"])["level"].mean().std() * TO_UNITS, UNIT, how + "camera")
    add(where, "difference between setups", side.groupby("setup")["level"].mean().std() * TO_UNITS, UNIT, how + "setup")
    fish = side.groupby(["fish_ID", "side"])["level"].mean().unstack()
    add(where, "left vs right side", stats.pearsonr(fish.left, fish.right)[0], "r", "Pearson, mean level per fish")
    add(where, "fish recorded on every setup", (side.groupby("fish_ID").setup.nunique() == 3).sum(), "fish", "count")

    by = traces.sort_values("frame_nr_new").groupby(["marking"] + config.KEYS).value_kalman
    level = by.median()["no_marking"]
    days = level.groupby(["fish_ID", "day"]).mean().groupby("fish_ID").std()
    add_range(where, "level per fish", level.groupby("fish_ID").median(), UNIT, "median over recordings")
    add(where, "between days", days.median(), UNIT, "s.d. of the daily means per fish, median over fish")
    add(where, "within a recording", by.std()["no_marking"].median(), UNIT, "s.d. over time, median over recordings")
    change = by.agg(lambda v: abs(v[-len(v) // 10:].mean() - v[:len(v) // 10].mean())).groupby("marking").median()
    how = "mean of the last minus the first 10% of frames, absolute, median over recordings"
    add(where, "change from start to end", change["no_marking"], UNIT, how)
    add_range(where, "change from start to end, markings", change[config.MARKINGS], UNIT, how)


def recordings_and_thresholds(traces):
    n = traces.drop_duplicates(config.KEYS).groupby("fish_ID").size()
    for name, v in (("fewest", n.min()), ("most", n.max()), ("median", n.median()), ("all", n.sum())):
        add("Methods: statistics", f"recordings per fish, {name}", v, "recordings", "count")
    where = "SI: slope thresholds and movement exclusion"
    for kind, name in (("", "uncorrected"), ("_ref", "corrected")):
        threshold = pd.read_csv(config.processed("thresholds" + kind), index_col="marking").threshold
        add(where, f"slope threshold of the bars, {name}", threshold["bar"], UNIT + " per s",
            "step1_traces.slope_thresholds")
    moving = high_movement_recordings(traces)
    left_out = traces.frame_movement_flag | pd.MultiIndex.from_frame(traces[config.KEYS]).isin(moving)
    add(where, "recordings with much movement", len(moving), "recordings", "at least 15% of frames in movement bursts")
    add(where, "recordings without much movement", n.sum() - len(moving), "recordings", "the others")
    add(where, "frames left out of the thresholds", percent(left_out), "%", "bursts and all frames of these recordings")


def range_over_light_period(corrected):
    ranges = corrected.groupby(config.KEYS + ["marking"]).value_kalman.agg(np.ptp).unstack()
    add("Results: first paragraph", "recordings with a response",
        percent(ranges[config.MARKINGS].max(axis=1) > 3 * ranges.no_marking), "%",
        "largest range of a marking > 3 x the range of the flank control")
    add("Methods: states", "range of the flank control", ranges.no_marking.median(), UNIT,
        "highest minus lowest value, median over recordings")


def states(traces):
    level = traces.pivot(index=config.KEYS + ["frame_nr_new"], columns="marking", values="value_kalman")
    contrast = level[config.MARKINGS].sub(level.no_marking, axis=0).groupby(config.KEYS)
    for name, d in (("after darkness", contrast.first()), ("at the end", contrast.last())):
        add("Results: states", f"fully pale {name}", percent(d[FLANK] <= config.PALING_FLOOR), "%",
            "recordings with a contrast up to the paling floor")
        add("Results: states", f"close to pale {name}", percent(d[FLANK] <= config.PALING_FLOOR + 5), "%",
            "contrast up to the paling floor + 5")
        add("Results: states", f"close to pale {name}", percent(d[FACE] <= 5), "%", "contrast up to 5")


def first_episodes(episodes):
    fish = per_fish(episodes)
    how = "median over fish of the fish's "
    add("Results: direction", "share of enhancing first episodes", fish["direction"].median(), "share", how + "share")
    add("Results: onset; Fig. S9 legend", "onset", fish["onset"].median(), "s", how + "median")
    add("Fig. S9 legend", "fish starting within 1 s", (fish["onset"] <= 1).sum(), "fish", "count")
    add("Fig. S9 legend", "fish starting after 4 s", (fish["onset"] > 4).sum(), "fish", "count")
    for q, name in ((0.5, "median"), (0.25, "lower quartile"), (0.75, "upper quartile")):
        add("Results: duration", f"duration, {name}", fish["duration"].quantile(q), "s", "over the medians per fish")
    for subset, name in (("no_highmove", "without recordings with much movement"),
                         ("no_rep1", "without the first light period")):
        subset_fish = per_fish(load_episodes(os.path.join(FOLDER, subset, "processed_data", "episodes_ref")))
        add("SI: sensitivity analyses", f"share of enhancing first episodes {name}",
            subset_fish["direction"][FLANK].median(), "share", how + "share")


def small_episodes(episodes):
    where = "SI: small first change episodes"
    e = episodes[episodes.marking.isin(config.MARKINGS)].reset_index(drop=True)
    small = (e.change.abs() < SMALL).rename("small")
    add(where, "first episodes", len(e), "episodes", "four markings")
    add(where, "small episodes", small.sum(), "episodes", f"change below {SMALL} units")
    add(where, "small episodes, share", percent(small), "%", "of the first episodes")
    gap = e.longest_gap >= config.GAP_FLAG_MIN_FRAMES
    add(where, "first episodes with a gap", gap.sum(), "episodes", f"gap of at least {config.GAP_FLAG_MIN_FRAMES} frames inside or beside it")
    add(where, "first episodes with a gap, share", percent(gap), "%", "of the first episodes")
    direction = np.where(e.direction == "enhancing", 1, -1)
    large = pd.Series(direction).where(~small, 0)
    usual = np.sign(large.groupby([e.fish_ID, e.marking]).transform("sum") - large)
    same = pd.Series(usual == direction)[usual != 0].groupby([small, e.marking]).mean() * 100
    for group, name in ((True, "small"), (False, "larger")):
        add(where, f"duration of {name} episodes", e.duration[small == group].median(), "s", "median over episodes")
        add_range(where, f"{name} episodes in the usual direction", same[group], "%",
                  "direction of most other larger episodes of the fish; lowest and highest of the markings")
    fish = per_fish(e[~small])
    add(where, "without small episodes, share enhancing", fish["direction"].median(), "share", "median over fish")
    add(where, "without small episodes, duration", fish["duration"].median(), "s",
        "median over fish of the fish's median")


def vertical_movement(corrected):
    where = "Methods and SI: vertical position"
    depth = load_depth()
    sink = (depth.loc[DEPTH_WINDOW + 1] - depth.loc[1]).dropna()
    add(where, "recordings in which the fish sank", percent(sink > 0), "%",
        "depth 2 s after light onset against depth at onset")
    add(where, "sinking at onset", sink.median(), "cm", "median over recordings, first 2 s")
    onset = onset_change().groupby(["group", "marking"]).change.median()
    add(where, f"change of fish that sank at least {config.MOVED_CM:g} cm", onset["sank"][["no_marking", "bar"]].median(), UNIT,
        "first 2 s, flank control and bars")
    paling = onset["sank"] - onset["steady"]
    add_range("Fig. S7 legend", "paling by sinking against the flank control's",
              100 * paling[config.MARKINGS] / paling["no_marking"], "%",
              "sinking minus steady fish; lowest and highest of the markings")

    raw = load_episodes("episodes")
    raw, ref = (e[e.marking.isin(FLANK)] for e in (raw, corrected))
    raw, ref = (e.assign(deeper=change_between(e, depth, e.start_frame, e.end_frame)) for e in (raw, ref))
    both = raw.merge(ref, on=config.KEYS + ["marking"], how="outer", suffixes=("", "_ref"))
    false = both[(both.direction == "fading") & (both.deeper >= config.MOVED_CM)]
    kept = false[false.direction_ref == "fading"]
    risen = both[(both.direction_ref == "fading") & (both.deeper_ref <= -config.MOVED_CM)]
    counts = {
        "flank traces that fade while the fish sinks": len(false),
        "of these, removed by the correction": len(false) - len(kept),
        "of these, still fading": len(kept),
        "still fading, but not while sinking": (kept.deeper_ref < config.MOVED_CM).sum(),
        "fades added by the correction while the fish rises": (risen.direction != "fading").sum()}
    for name, v in counts.items():
        add(where, name, v, "traces", f"first episode of stripe and bars; at least {config.MOVED_CM:g} cm between its start and end")
    add(where, "size of the fades that stay", 100 * (kept.change_ref / kept.change).median(), "%",
        "corrected against uncorrected, median")

    still = still_recordings(depth)
    n = corrected.groupby(config.KEYS).ngroups
    kept = sum(k in still for k in corrected.groupby(config.KEYS).groups)
    how = f"recordings without vertical movement of at least {config.MOVED_CM:g} cm within 2 s in the first {config.EARLY_MOVEMENT_S:g} s"
    add(where, "check (iv): recordings kept", kept, "recordings", how)
    add(where, "check (iv): recordings kept, share", 100 * kept / n, "%", how)


def phases_and_coupling():
    data, rows = load_phase_data(), {}
    for m in config.MARKINGS:
        slope = average_slope(data[m]["level"])
        share = np.nanmean(agreement(data[m]["sign"], slope), axis=0)
        steep = np.percentile(np.abs(slope), 95)
        rows[m] = dict(core=CORE * steep, edge=EDGE * steep, peak=share.max(),
                       rho=stats.spearmanr(share, np.abs(slope))[0])
    d = pd.DataFrame(rows).T
    add("Methods: phases", "core threshold", d.core, UNIT + " per s",
        f"{CORE} x the 95th percentile of the average slope")
    add("Methods: phases", "edge threshold", d.edge, UNIT + " per s",
        f"{EDGE} x the 95th percentile of the average slope")
    add_range("Results: phases", "agreement at the peak", d.peak, "share", "lowest and highest of the markings")
    add_range("Results: phases", "agreement against steepness", d.rho, "Spearman ρ",
              "over frames; lowest and highest of the markings")
    phases = pd.read_csv(config.processed("phases"))
    rise = phases[(phases.phase == "rise") & phases.marking.isin(FLANK)]
    add("Results: phases", "length of the rise", (rise.b - rise.a).groupby(rise.marking).max(), "s",
        "processed_data/phases.csv")
    curves = [np.isnan(v).ravel() for pair in coupling_curves(*load_coupling_data()).values() for v in pair.values()]
    add("Methods: coupling", "windows left out", percent(np.concatenate(curves)), "%",
        f"fewer than {WINDOW_S * FPS / 2:.0f} frames; share of recordings x frames x pairs")


def atypical_fish():
    fish = trajectories().groupby(["marking", "fish_ID"]).mean()
    r = {}
    for m in config.MARKINGS:
        d = fish.loc[m]
        for f in d.index:
            r[m, f] = np.corrcoef(d.loc[f], d.drop(index=f).mean())[0, 1]
    r, how = pd.Series(r).unstack(), "Pearson r of the mean trajectory with that of the other fish"
    add("Results: individual fish", "median over fish", r.median(axis=1)[FLANK], "r", how)
    others = []
    for f, m, _ in CASES[:2]:
        add("Results: individual fish", f"{f}, {NAME[m]}", r.loc[m, f], "r", how)
        others.append(r[f].drop(m))
    add_range("Results: individual fish", "these two fish, other markings", pd.concat(others), "r", how)


def iris_parts():
    parts = load_iris_parts()
    course = parts.groupby(["fish_ID", "t_s"])[["stripe", "rest"]].mean()
    r = course.groupby("fish_ID").apply(lambda d: d.stripe.corr(d.rest))
    add("Methods: stage 4", "intraorbital stripe against the rest of the iris", r.median(), "r",
        "Pearson over time per fish, median over fish")
    recordings, fish = iris_differences(parts)
    paler = fish["female"][fish["female"] < 0]
    share = (recordings["female"] < 0).groupby("fish_ID").mean()[paler.index]
    where = "Results: intraorbital stripe"
    add(where, "females with a paler intraorbital stripe", len(paler), "fish", "median difference below 0")
    add(where, "males with a paler intraorbital stripe", (fish["male"] < 0).sum(), "fish", "median difference below 0")
    add_range(where, "these females, difference", -paler, UNIT, "rest of the iris minus stripe")
    add_range(where, "these females, recordings with a paler stripe", 100 * share, "%", "share per fish")


def numbers_in_text():
    columns = ["video_ID", "side", "frame_nr", "frame_nr_new", "light_on", "white_ref", "black_ref", "no_marking"]
    sides = pd.read_csv(config.processed("sides"), usecols=config.KEYS + columns + config.MARKINGS)
    lit = sides[sides.light_on]
    values = standardise(lit)
    agreement_of_sides(values)
    references(lit)
    hand_measured()
    traces, corrected = (pd.read_csv(config.processed(n)) for n in ("frames", "frames_ref"))
    flank_control(values, traces)
    sides_combined()
    recordings_and_thresholds(traces)
    range_over_light_period(corrected)
    states(traces)
    episodes = load_episodes("episodes_ref")
    first_episodes(episodes)
    small_episodes(episodes)
    vertical_movement(episodes)
    phases_and_coupling()
    atypical_fish()
    iris_parts()
    keypoints()
    flank_boxes()
    pd.DataFrame(ROWS).to_csv(config.table("numbers_in_text"), index=False, encoding="utf-8-sig")
    print(f"{len(ROWS)} numbers")
