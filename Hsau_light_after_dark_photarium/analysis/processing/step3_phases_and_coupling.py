import itertools

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config
import significance_tests as T
from read_export import FPS
from step1_traces import savgol, signed_slope

N_FRAMES = config.TRACE_MAX_FRAMES

# Phases of the average trace
CORE, EDGE = 0.30, 0.10
MIN_PHASE_FRAMES = 5
MIN_FRAMES = 10
AGREEMENT_BOOT = 400


def load_phase_data():
    traces = pd.read_csv(config.processed("frames_ref"))
    out = {}
    for m, d in traces[traces.marking.isin(config.MARKINGS)].groupby("marking"):
        level, sign = {}, {}
        for key, g in d.groupby(config.KEYS):
            g = g.sort_values("frame_nr_new")
            level[key] = g.set_index("frame_nr_new").value_kalman
            sign[key] = pd.Series(np.sign(signed_slope(g.frame_nr_new.to_numpy(float), g.value_kalman.to_numpy())),
                                  index=g.frame_nr_new)
        frames = range(1, N_FRAMES + 1)
        level, sign = (pd.DataFrame(x).T.reindex(columns=frames).rename_axis(index=config.KEYS, columns="frame")
                       for x in (level, sign))
        out[m] = dict(level=level.interpolate(axis=1, limit_area="inside").groupby("fish_ID").mean(),
                      sign=sign[sign.notna().sum(axis=1) > MIN_FRAMES])
    return out


def average_slope(fish_levels):
    mean = fish_levels.stack().groupby("frame").mean().to_numpy()
    return savgol(np.gradient(savgol(mean, 21, 3)) * FPS)


def find_phases(slope):
    peak = float(np.percentile(np.abs(slope), 95))
    out = []
    for sign in (1, -1):
        edge = np.r_[False, sign * slope >= EDGE * peak, False].astype(int)
        for a, b in zip(np.flatnonzero(np.diff(edge) == 1), np.flatnonzero(np.diff(edge) == -1)):
            if (sign * slope[a:b]).max() >= CORE * peak and b - a >= MIN_PHASE_FRAMES:
                out.append((sign, (a + 1) / FPS, b / FPS))
    return sorted(out, key=lambda p: p[1])


def agreement(sign, slope):
    s = sign.to_numpy()
    return np.where(np.isfinite(s), (s == np.sign(slope)).astype(float), np.nan)


def confidence_band(agree):
    rng = np.random.default_rng(0)
    n = len(agree)
    boot = np.array([np.nanmean(agree[rng.integers(0, n, n)], axis=0) for _ in range(AGREEMENT_BOOT)])
    return np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)


def _test(marking, phase, per_fish):
    sign, a, b = phase
    w = T.wilcoxon(per_fish - 0.5)
    return dict(marking=marking, phase="rise" if sign > 0 else "fall", a=a, b=b, n_fish=len(per_fish),
                median_agree=float(np.median(per_fish)), p_raw=w["p"], W=w["statistic"], effect=w["effect"],
                per_fish=per_fish)


def fish_level_tests(data):
    t = np.arange(1, N_FRAMES + 1) / FPS
    rows = []
    for m in config.MARKINGS:
        slope = average_slope(data[m]["level"])
        agree, fish = agreement(data[m]["sign"], slope), data[m]["sign"].index.get_level_values("fish_ID")
        for phase in find_phases(slope):
            inside = (t >= phase[1]) & (t <= phase[2])
            rows.append(_test(m, phase, np.array([np.nanmean(agree[fish == f][:, inside]) for f in np.unique(fish)])))
    out = pd.DataFrame(rows)
    out["p_holm"] = T.holm(out.p_raw)
    return out


def leave_one_fish_out(data):
    """The same tests with the phases taken from the average of the other fish. A fish is tested in its own version
    of a phase: the one of the same direction with the longest overlap."""
    t = np.arange(1, N_FRAMES + 1) / FPS
    rows = []
    for m in config.MARKINGS:
        level, sign = data[m]["level"], data[m]["sign"]
        phases = find_phases(average_slope(level))
        values = [[] for _ in phases]
        for f in level.index:
            own = sign[sign.index.get_level_values("fish_ID") == f]
            if own.empty:
                continue
            slope = average_slope(level.drop(index=f))
            agree = agreement(own, slope)
            held_out = find_phases(slope)
            for v, (d, a, b) in zip(values, phases):
                overlap = [(min(b, b2) - max(a, a2), a2, b2) for d2, a2, b2 in held_out
                           if d2 == d and min(b, b2) > max(a, a2)]
                if overlap:
                    _, a2, b2 = max(overlap)
                    v.append(np.nanmean(agree[:, (t >= a2) & (t <= b2)]))
        rows += [_test(m, p, np.array(v)) for p, v in zip(phases, values)]
    out = pd.DataFrame(rows)
    out["p_holm"] = T.holm(out.p_raw)
    return out


def phase_rows(tests, group="", note=""):
    return [T.wilcoxon_row("Fig. 4B", "agreement vs 0.5", f"{T.NAME[r.marking]} {r.phase} [{r.a:.0f}-{r.b:.0f}s]{group}",
                           "chance 0.5", r.n_fish, dict(statistic=r.W, p=r.p_raw, effect=r.effect), r.p_holm,
                           f"median_agree={r.median_agree:.3f}{note}") for r in tests.itertuples()]


def test_phases():
    data = load_phase_data()
    tests = fish_level_tests(data)
    tests.drop(columns="per_fish").to_csv(config.processed("phases"), index=False)
    out = phase_rows(tests) + phase_rows(leave_one_fish_out(data), ", phases without this fish",
                             "; phases derived without the tested fish (leave one fish out), Holm over these 9")
    pd.DataFrame(out).to_csv(config.table("phases"), index=False)


# Coupling between the markings
WINDOW_S = 5.0
TIME = np.arange(1, N_FRAMES + 1) / FPS
PAIRS = list(itertools.combinations(config.MARKINGS, 2))
MAIN_PAIRS = [("stripe", "bar"), ("bar", "eye"), ("eyebar", "eye")]
COUPLING_BOOT = 1000


def load_coupling_data(traces="frames_ref"):
    traces = pd.read_csv(config.processed(traces))
    traces = traces[traces.marking.isin(config.MARKINGS)]
    frames = range(1, N_FRAMES + 1)
    recordings = []
    for (_, fish, _), d in traces.groupby(config.KEYS):
        level = d.pivot(index="frame_nr_new", columns="marking", values="value_kalman").reindex(frames)
        if level.shape[1] == len(config.MARKINGS):
            moving = d.groupby("frame_nr_new").frame_movement_flag.max().reindex(frames, fill_value=False)
            recordings.append((fish, {m: level[m].to_numpy() for m in config.MARKINGS}, ~moving.to_numpy(bool)))
    average = {}
    for m in config.MARKINGS:
        by_fish = {}
        for fish, level, _ in recordings:
            by_fish.setdefault(fish, []).append(level[m])
        average[m] = np.nanmean([np.nanmean(np.vstack(v), axis=0) for v in by_fish.values()], axis=0)
    return recordings, average


def concordance(x, y, range_x, range_y, window_s):
    half = int(round(window_s * FPS)) // 2
    pad = np.full(half, np.nan)
    X, Y = (sliding_window_view(np.concatenate([pad, v, pad]), 2 * half + 1) for v in (x, y))
    ok = np.isfinite(X) & np.isfinite(Y)
    n = ok.sum(1).astype(float)
    X, Y = np.where(ok, X, 0.0), np.where(ok, Y, 0.0)
    sx, sy = X.sum(1), Y.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = (X * Y).sum(1) / n - (sx / n) * (sy / n)
        var_x = (X * X).sum(1) / n - (sx / n) ** 2
        var_y = (Y * Y).sum(1) / n - (sy / n) ** 2
        scale = var_x * (range_y / range_x) + var_y * (range_x / range_y)
        c = 2.0 * cov / scale
    c[(n < half) | (scale <= 1e-12)] = np.nan
    return np.clip(c, -1.0, 1.0)


def coupling_curves(recordings, average, window_s=WINDOW_S):
    span = {m: float(np.nanmax(v) - np.nanmin(v)) for m, v in average.items()}
    out = {p: {} for p in PAIRS}
    for fish, level, still in recordings:
        level = {m: np.where(still, v, np.nan) for m, v in level.items()}
        for a, b in PAIRS:
            out[a, b].setdefault(fish, []).append(concordance(level[a], level[b], span[a], span[b], window_s))
    return {p: {f: np.vstack(v) for f, v in fish.items()} for p, fish in out.items()}


def mean_curve(curves):
    fish = np.vstack([np.nanmedian(v, axis=0) for v in curves.values()])
    rng = np.random.default_rng(0)
    n = len(fish)
    boot = np.array([np.nanmean(fish[rng.integers(0, n, n)], axis=0) for _ in range(COUPLING_BOOT)])
    return np.nanmean(fish, axis=0), np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)


def phase_windows():
    p = pd.read_csv(config.processed("phases"))
    p = p[(p.p_holm < 0.05) & (p.median_agree > 0.5)].sort_values("a")
    by_marking = {m: p[p.marking == m] for m in config.MARKINGS}
    return {pair: by_marking[max(pair, key=lambda m: len(by_marking[m]))] for pair in PAIRS}


def coupling_tests(curves):
    rows = []
    for pair, phases in phase_windows().items():
        for phase in phases.itertuples():
            inside = (TIME >= phase.a) & (TIME <= phase.b)
            per_fish = []
            for v in curves[pair].values():
                v = v[:, inside]
                v = v[np.isfinite(v).any(axis=1)]
                per_fish.append(np.median(np.nanmedian(v, axis=1)) if len(v) else np.nan)
            per_fish = np.array(per_fish)[np.isfinite(per_fish)]
            w = T.wilcoxon(per_fish)
            rows.append(dict(a_marking=pair[0], b_marking=pair[1], phases_from=phase.marking, phase=phase.phase,
                             a=phase.a, b=phase.b, n=len(per_fish), median=float(np.median(per_fish)), W=w["statistic"], p_raw=w["p"],
                             effect=w["effect"], per_fish=per_fish))
    out = pd.DataFrame(rows)
    out["p_holm"] = T.holm(out.p_raw)
    return out


def test_coupling():
    test = "concordance vs 0"
    result = lambda r: dict(statistic=r.W, p=r.p_raw, effect=r.effect)
    data = load_coupling_data()
    rows = []
    for r in coupling_tests(coupling_curves(*data)).itertuples():
        figure = "Fig. 5B" if (r.a_marking, r.b_marking) in MAIN_PAIRS else "Fig. S10: b (fish-level coupling within phase)"
        rows.append(T.wilcoxon_row(
            figure, test, f"{T.NAME[r.a_marking]}-{T.NAME[r.b_marking]} {r.phase} [{r.a:.0f}-{r.b:.0f}s]",
            "0 (no coupling)", r.n, result(r), r.p_holm,
            f"phases_from={T.NAME[r.phases_from]}; median_rho_c={r.median:.3f}"))
    pd.DataFrame(rows).to_csv(config.table("coupling"), index=False)
    rows = []
    for label, curves in (("3-s windows", coupling_curves(*data, window_s=3.0)), ("8-s windows", coupling_curves(*data, window_s=8.0))):
        for r in coupling_tests(curves).itertuples():
            rows.append(T.wilcoxon_row(
                f"Coupling (Figs 5B, S10B), {label}", test, f"{T.NAME[r.a_marking]} – {T.NAME[r.b_marking]}",
                f"{r.phase} {r.a:.1f}–{r.b:.1f} s", r.n, result(r), r.p_holm,
                f"median ρc {r.median:.2f}; Holm over all pair x phase tests of this version"))
    pd.DataFrame(rows).to_csv(config.table("coupling_checks"), index=False)
