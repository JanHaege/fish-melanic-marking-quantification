import numpy as np
import pandas as pd
from kneed import KneeLocator
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import savgol_filter

import config
import read_export as export
from read_export import FPS, Y_MAX, Y_MIN

# Smoothing of one trace
OUTLIER_WIN, OUTLIER_Z, OUTLIER_ITER = 31, 2.5, 3
SIDE_WINDOW, SIDE_MIN_PAIRS = 100, 10
SLOPE_WIN, SLOPE_POLY = 21, 2

KALMAN_NOISE = 0.01
KALMAN_LAMBDA = 2000.0
BAND_K, BAND_MIN, BAND_MAX, BAND_WIN = 2.0, 1.0, 4.0, 30

KNEE_MAX_POINTS, KNEE_CLIP_PCTL, KNEE_START_PCTL = 2000, 99.0, 1.0


def savgol(y, window=SLOPE_WIN, polyorder=SLOPE_POLY):
    w = min(int(window), len(y))
    if w % 2 == 0:
        w -= 1
    if w < 3:
        return y.copy()
    return savgol_filter(y, w, polyorder, mode="interp")


def _reassess_dense_outliers(series, is_out, baseline, min_run_len=5, min_local_frac=0.5):
    n = len(series)
    is_out, reassessed = is_out.copy(), np.zeros(n, bool)
    clean_idx = np.where(~is_out)[0]
    if len(clean_idx) < 4:
        return is_out, reassessed
    clean_resid = series[clean_idx] - baseline[clean_idx]
    med = float(np.median(clean_resid))
    mad = float(np.median(np.abs(clean_resid - med)))
    if mad == 0:
        return is_out, reassessed
    i = 0
    while i < n:
        if not is_out[i]:
            i += 1
            continue
        j = i
        while j < n and is_out[j]:
            j += 1
        run = j - i
        local_frac = float(is_out[max(0, i - run):min(n, j + run)].mean())
        if run >= min_run_len or local_frac >= min_local_frac:
            anchors = np.concatenate([clean_idx[clean_idx < i][-5:], clean_idx[clean_idx >= j][:5]])
            line = np.interp(np.arange(i, j, dtype=float), anchors.astype(float), series[anchors])
            z = 0.6745 * np.abs(series[i:j] - line - med) / mad
            is_out[i:j] = z > OUTLIER_Z
            reassessed[i:j] = True
        i = j
    return is_out, reassessed


def _outliers(series):
    working, is_out = series.copy(), np.zeros(len(series), bool)
    for _ in range(OUTLIER_ITER):
        baseline = savgol(working, OUTLIER_WIN)
        residuals = working - baseline
        med = np.median(residuals)
        mad = np.median(np.abs(residuals - med))
        if mad == 0:
            break
        new_out = np.abs(0.6745 * (residuals - med) / mad) > OUTLIER_Z
        is_out |= new_out
        working[new_out] = baseline[new_out]
    baseline = savgol(working, OUTLIER_WIN)
    is_out, reassessed = _reassess_dense_outliers(series, is_out, baseline)
    working = series.copy()
    working[is_out] = baseline[is_out]
    return is_out, savgol(working, OUTLIER_WIN), reassessed


def clean_side(series, min_dev):
    values = series.values.astype(float)
    is_out, baseline, reassessed = _outliers(values)
    small = is_out & (np.abs(values - baseline) < min_dev)
    is_out, reassessed = is_out & ~small, reassessed & ~small
    values[is_out] = baseline[is_out]
    return dict(clean=pd.Series(values, index=series.index), reassessed=pd.Series(reassessed, index=series.index),
                outlier_rate=float(is_out.mean()))


def combine_sides(left, right):
    lc, rc = left["clean"], right["clean"]
    common = np.intersect1d(lc.index.values, rc.index.values)
    if len(common) < 5:
        return None
    l_re, r_re = left["reassessed"].reindex(common).to_numpy(bool), right["reassessed"].reindex(common).to_numpy(bool)
    reliable = ~l_re & ~r_re
    lv, rv = lc.reindex(common).to_numpy(), rc.reindex(common).to_numpy()
    offsets = []
    for start in range(int(common.min()), int(common.max()) + 1, SIDE_WINDOW):
        w = (common >= start) & (common < start + SIDE_WINDOW)
        if w.sum() < 3:
            continue
        if (w & reliable).sum() >= SIDE_MIN_PAIRS // 2:
            w = w & reliable
        offsets.append(float(np.median(lv[w] - rv[w])))
    offset = float(np.median(offsets)) if offsets else 0.0
    lv, rv = lv - offset / 2.0, rv + offset / 2.0
    values = np.where(l_re & ~r_re, rv, np.where(r_re & ~l_re, lv, (lv + rv) / 2.0))
    return dict(frames=common, values=values, offset=offset)


def _kalman(y):
    n = len(y)
    F, H, I = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[1.0, 0.0]]), np.eye(2)
    Qm, Rm = KALMAN_NOISE * np.array([[0.25, 0.5], [0.5, 1.0]]), np.eye(1)
    x, P = np.array([y[0], 0.0]), np.eye(2)
    x_prior, P_prior = np.empty((n, 2)), np.empty((n, 2, 2))
    x_post, P_post = np.empty((n, 2)), np.empty((n, 2, 2))
    for i in range(n):
        x, P = F @ x, F @ P @ F.T + Qm
        x_prior[i], P_prior[i] = x, P
        if np.isfinite(y[i]):
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm)
            x, P = x + K.flatten() * (y[i] - (H @ x)[0]), (I - K @ H) @ P
        x_post[i], P_post[i] = x, P
    xs = x_post.copy()
    for i in range(n - 2, -1, -1):
        C = P_post[i] @ F.T @ np.linalg.inv(P_prior[i + 1])
        xs[i] = x_post[i] + C @ (xs[i + 1] - x_prior[i + 1])
    return xs[:, 0].copy()


def _smooth(y):
    """Kalman smoothing, then the smoothest curve inside a noise-dependent band around it."""
    n = len(y)
    rolling = lambda s: s.rolling(BAND_WIN, center=True, min_periods=BAND_WIN // 4)
    level = _kalman(y)

    resid = pd.Series(y - level)
    local = 1.4826 * rolling((resid - rolling(resid).median()).abs()).median().bfill().ffill()
    band = np.clip(BAND_K * local.to_numpy(), BAND_MIN, BAND_MAX)

    def objective(z):
        dc, d = z - level, np.diff(z)
        grad = 2.0 * dc
        grad[1:] += 2.0 * KALMAN_LAMBDA * d
        grad[:-1] -= 2.0 * KALMAN_LAMBDA * d
        return float(np.dot(dc, dc) + KALMAN_LAMBDA * np.dot(d, d)), grad

    return minimize(objective, level.copy(), jac=True, method="L-BFGS-B", bounds=list(zip(level - band, level + band)),
                    options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8}).x


def smooth(frames, values):
    grid = np.arange(np.min(frames), np.max(frames) + 1)
    y = pd.Series(values, index=frames).reindex(grid).to_numpy(float)
    return _smooth(y)[np.isfinite(y)]


def signed_slope(frames, level):
    grid = np.arange(np.min(frames), np.max(frames) + 1)
    y = pd.Series(level, index=frames).reindex(grid).interpolate().to_numpy()
    return savgol(np.gradient(y, grid) * FPS)[np.searchsorted(grid, frames)]


PLATEAU = 0.99


def _knee(slopes):
    """The slope threshold and the two ends of the plateau. The knee of the sorted slopes is not sharply defined: the knee
    criterion is nearly flat around its maximum, so the slope at the maximum itself moves with small changes of the
    data. The plateau is the range of slopes at which the criterion is within 1 % of its maximum, and the threshold
    is its middle."""
    hi, lo = np.percentile(slopes, KNEE_CLIP_PCTL), np.percentile(slopes, 100.0 - KNEE_CLIP_PCTL)
    xs = np.sort(np.clip(slopes, lo, hi))
    ys = np.arange(1, len(xs) + 1) / len(xs)
    first = int(len(xs) * KNEE_START_PCTL / 100.0)
    xs, ys = xs[first:], ys[first:]
    if len(xs) > KNEE_MAX_POINTS:
        idx = np.linspace(0, len(xs) - 1, KNEE_MAX_POINTS).astype(int)
        xs, ys = xs[idx], ys[idx]
    k = KneeLocator(xs, ys, curve="concave", direction="increasing")
    near = xs[k.y_difference >= PLATEAU * k.y_difference.max()]
    return (near.min() + near.max()) / 2, near.min(), near.max()


def slope_threshold(slopes):
    s = np.abs(np.asarray(slopes, float))
    return tuple(map(float, _knee(s[np.isfinite(s)])))


# Traces per recording
VALUES = config.MARKINGS + ["no_marking"]
TRACE_COLUMNS = config.KEYS + ["frame_nr_new", "marking", "value", "value_kalman", "frame_movement_flag"]

HIGH_MOVEMENT = 0.15


def number_light_frames(sides):
    """light_on and frame_nr_new (1 = first frame at full light) of every camera side, up to TRACE_MAX_FRAME"""
    sides["frame_nr_new"], sides["light_on"] = np.nan, False
    for _, d in sides.groupby(["day", "video_ID"], sort=False):
        index = d.index[export.full_light(d.white_ref)][:config.TRACE_MAX_FRAMES]
        sides.loc[index, "frame_nr_new"] = np.arange(1, len(index) + 1)
        sides.loc[index, "light_on"] = True
    return sides


def standardise(lit):
    out = lit.copy()
    for _, d in lit.groupby(["day", "video_ID"], sort=False):
        white, black = float((255.0 - d.white_ref).mean()), float((255.0 - d.black_ref).mean())
        for m in VALUES:
            out.loc[d.index, m] = (255.0 - d[m] - white) / (black - white) * 100.0
    return out


def combined_traces(lit):
    min_dev = config.OUTLIER_MIN_DEV_UNITS * 100.0 / (Y_MAX - Y_MIN)
    traces, qc = [], []
    for key, d in lit.groupby(config.KEYS):
        movement = d.groupby("frame_nr_new").movement.max()
        for m in VALUES:
            sides = {}
            for side in ("left", "right"):
                v = d[d.side == side].set_index("frame_nr_new")[m].sort_index().dropna()
                if len(v) >= 5:
                    sides[side] = clean_side(v, min_dev)
            if not sides:
                continue
            if len(sides) == 2:
                c = combine_sides(sides["left"], sides["right"])
                if c is None:
                    continue
            else:
                clean = next(iter(sides.values()))["clean"]
                c = dict(frames=clean.index.to_numpy(), values=clean.to_numpy(), offset=0.0)
            traces.append(pd.DataFrame(dict(zip(config.KEYS, key), frame_nr_new=c["frames"].astype(int), marking=m,
                                            value=c["values"], value_kalman=smooth(c["frames"], c["values"]),
                                            frame_movement_flag=movement.reindex(c["frames"]).to_numpy())))
            qc.append(dict(zip(config.KEYS, key), marking=m, global_offset=c["offset"],
                           **{f"outlier_rate_{s}": x["outlier_rate"] for s, x in sides.items()}))
    return pd.concat(traces, ignore_index=True), pd.DataFrame(qc)


def high_movement_recordings(traces):
    share = traces.drop_duplicates(config.KEYS + ["frame_nr_new"]).groupby(config.KEYS).frame_movement_flag.mean()
    return share.index[share >= HIGH_MOVEMENT]


def slope_thresholds(traces):
    still = ~(traces.frame_movement_flag
              | pd.MultiIndex.from_frame(traces[config.KEYS]).isin(high_movement_recordings(traces)))
    slope = pd.concat([pd.Series(signed_slope(d.frame_nr_new.to_numpy(), d.value_kalman.to_numpy()), index=d.index)
                       for _, d in traces.groupby(config.KEYS + ["marking"], sort=False)])
    rows = [dict(zip(("marking", "threshold", "plateau_low", "plateau_high"), (m, *slope_threshold(s))))
            for m, s in slope.reindex(traces.index)[still].groupby(traces.marking[still])]
    print(f"{int((~still).sum()):,} of {len(traces):,} frames left out of the thresholds")
    return pd.DataFrame(rows)


def process_traces():
    sides = number_light_frames(export.load_sides())
    sides.to_csv(config.processed("sides"), index=False)
    traces, qc = combined_traces(standardise(sides[sides.light_on]))
    qc.to_csv(config.processed("side_qc"), index=False)
    for c in ("value", "value_kalman"):
        traces[c] = Y_MIN + traces[c] / 100.0 * (Y_MAX - Y_MIN)
    traces[TRACE_COLUMNS].to_csv(config.processed("frames"), index=False)
    slope_thresholds(traces).to_csv(config.processed("thresholds"), index=False)


# Traces relative to the flank control
REF = "no_marking"


def referenced(traces):
    traces = traces.assign(value=(traces.value - Y_MIN) / (Y_MAX - Y_MIN) * 100.0)
    control = {k: d.set_index("frame_nr_new").value for k, d in traces[traces.marking == REF].groupby(config.KEYS)}
    out = []
    for key, d in traces[traces.marking != REF].groupby(config.KEYS + ["marking"], sort=False):
        if key[:3] not in control:
            continue
        c = control[key[:3]].reindex(d.frame_nr_new).to_numpy()
        if not np.isfinite(c).any():
            continue
        x = d.value.to_numpy() - (c - np.nanmedian(c))
        ok = np.isfinite(x)
        if ok.sum() < 5:
            continue
        out.append(d[ok].assign(value=x[ok], value_kalman=smooth(d.frame_nr_new[ok].to_numpy(), x[ok])))
    out = pd.concat(out, ignore_index=True)
    for c in ("value", "value_kalman"):
        out[c] = Y_MIN + out[c] / 100.0 * (Y_MAX - Y_MIN)
    return out


def mean_over_fish(traces):
    fish = traces.groupby(["marking", "fish_ID", "frame_nr_new"], as_index=False).value_kalman.mean()
    rows = []
    for (m, f), v in fish.groupby(["marking", "frame_nr_new"]).value_kalman:
        half = v.sem() * stats.t.ppf(0.975, len(v) - 1) if len(v) > 1 else np.nan
        rows.append(dict(marking=m, frame_nr_new=f, mean=float(np.mean(v.to_numpy())), ci_lower=v.mean() - half,
                         ci_upper=v.mean() + half, n_fish=len(v)))
    return pd.DataFrame(rows)


def still_recordings(depth=None):
    """Recordings except those in which the fish moved vertically by at least MOVED_CM within 2 s during the first EARLY_MOVEMENT_S
    of light, or without a depth (check (iv) and Fig. S7F: left out of the uncorrected traces)."""
    depth = load_depth() if depth is None else depth
    n = int(config.EARLY_MOVEMENT_S * FPS)
    still = {k for k, z in depth.items()
             if np.nanmax(np.abs(z.to_numpy()[DEPTH_WINDOW:n + DEPTH_WINDOW] - z.to_numpy()[:n])) < config.MOVED_CM}
    return still


def without_vertical_movement(traces):
    """Uncorrected traces without the recordings in which the fish moved vertically early in the light period."""
    still = still_recordings()
    keep = [k in still for k in zip(traces.day, traces.fish_ID, traces.repetition)]
    out = traces[keep]
    print(f"{out.groupby(config.KEYS).ngroups} of {traces.groupby(config.KEYS).ngroups} recordings kept without early vertical movement")
    return out


def subtract_flank_control():
    traces = pd.read_csv(config.processed("frames"))
    thresholds = pd.read_csv(config.processed("thresholds"))
    if config.UNCORRECTED:
        still = without_vertical_movement(traces)
        still[TRACE_COLUMNS].to_csv(config.processed("frames_ref"), index=False)
        thresholds.to_csv(config.processed("thresholds_ref"), index=False)
        mean_over_fish(still).to_csv(config.processed("group_mean_ref"), index=False)
        return
    ref = referenced(traces)
    thresholds_ref = slope_thresholds(ref)
    both = pd.concat([ref[TRACE_COLUMNS], traces[traces.marking == REF]], ignore_index=True)
    both.to_csv(config.processed("frames_ref"), index=False)
    thresholds_ref = pd.concat([thresholds_ref, thresholds[thresholds.marking == REF]], ignore_index=True)
    thresholds_ref.to_csv(config.processed("thresholds_ref"), index=False)
    mean_over_fish(both).to_csv(config.processed("group_mean_ref"), index=False)


# Depth of the fish
DEPTH_WINDOW = 20
SMALL_GAP = config.GAP_FLAG_MIN_FRAMES - 1   # gaps shorter than a flagged gap are filled, longer ones stay empty


def measure_depth():
    kp = export.keypoints(["k01_y", "k12_y"])
    kp["depth_cm"] = (kp.k01_y + kp.k12_y) / 2 / config.PX_PER_CM
    sides = pd.read_csv(config.processed("sides"),
                        usecols=config.KEYS + ["video_ID", "frame_nr", "frame_nr_new", "light_on"])
    kp = kp[kp.k01_y.notna() | kp.k12_y.notna()].rename(columns={"frame": "frame_nr"})
    kp = kp.merge(sides[sides.light_on], on=["day", "video_ID", "frame_nr"])
    kp["frame_nr_new"] = kp.frame_nr_new.astype(int)
    depth = kp.groupby(config.KEYS + ["frame_nr_new"]).depth_cm.mean()
    depth.to_csv(config.processed("depth"), float_format="%.4f")


def load_depth():
    d = pd.read_csv(config.processed("depth")).pivot(index="frame_nr_new", columns=config.KEYS, values="depth_cm")
    return d.reindex(range(1, config.TRACE_MAX_FRAMES + 1)).interpolate(limit=SMALL_GAP)


# Parts of the iris
IRIS_PARTS = {"internal_eyebar": "stripe", "iris_outside_eyebar": "rest"}
IRIS_SMOOTH_FRAMES = 5


def load_iris_parts():
    sex = export.fish_info().sex
    parts = []
    for path, m in export.recordings():
        if sex[m["fish"]] == "unknown":
            continue
        frames = export.read(path, "frames", usecols=["frame", "white_up", "black_up"])
        face = export.read(path, "face").set_index("frame").reindex(frames.frame).reset_index()
        lit = export.full_light(frames.white_up)
        frames, face = 255.0 - frames.iloc[lit], 255.0 - face[list(IRIS_PARTS)].iloc[lit]
        white, black = frames.white_up.mean(), frames.black_up.mean()
        values = Y_MIN + (face - white) / (black - white) * (Y_MAX - Y_MIN)
        d = values.rename(columns=IRIS_PARTS).rolling(IRIS_SMOOTH_FRAMES, center=True, min_periods=1).mean()
        d = d.assign(fish_ID=m["fish"], sex=sex[m["fish"]], day=m["day"], repetition=m["rep"],
                     t_s=np.arange(1, len(d) + 1) / FPS)
        parts.append(d.iloc[:config.TRACE_MAX_FRAMES])
    return pd.concat(parts, ignore_index=True)


def iris_differences(parts):
    d = (parts.stripe - parts.rest).groupby([parts[c] for c in ("sex", "fish_ID", "day", "repetition")]).mean()
    return d, d.groupby(["sex", "fish_ID"]).median()
