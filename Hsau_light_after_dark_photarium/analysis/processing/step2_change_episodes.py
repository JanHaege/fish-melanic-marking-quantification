import numpy as np
import pandas as pd

import config
from read_export import FPS
from step1_traces import signed_slope

EXTENSION = 0.5
KEYS = config.KEYS + ["marking"]


def first_episode(frames, level, threshold):
    slope = signed_slope(frames, level)
    steep = np.abs(slope) >= threshold
    if not steep.any():
        return None
    first = int(np.argmax(steep))
    same = slope * np.sign(slope[first]) >= EXTENSION * threshold
    start = first - int(np.argmin(np.r_[same[first::-1], False])) + 1
    end = first + int(np.argmin(np.r_[same[first:], False])) - 1
    gaps = np.diff(frames[max(start - 1, 0):end + 2]) - 1
    return dict(start_frame=int(frames[start]), end_frame=int(frames[end]),
                direction="enhancing" if slope[first] > 0 else "fading", change=float(level[end] - level[start]),
                longest_gap=int(gaps.max(initial=0)))


def first_episodes(traces, thresholds):
    rows = []
    threshold = thresholds.set_index("marking")[config.THRESHOLD]
    for key, d in traces.groupby(KEYS):
        d = d.sort_values("frame_nr_new")
        e = first_episode(d.frame_nr_new.to_numpy(float), d.value_kalman.to_numpy(float), threshold[key[-1]])
        if e:
            rows.append(dict(zip(KEYS, key), **e))
    out = pd.DataFrame(rows)
    gap = out.longest_gap >= config.GAP_FLAG_MIN_FRAMES
    print(f"{len(out)} first change episodes, {int(gap.sum())} with a gap")
    return out


def find_episodes():
    for kind in ("", "_ref"):
        traces = pd.read_csv(config.processed("frames" + kind))
        thresholds = pd.read_csv(config.processed("thresholds" + kind), float_precision="round_trip")
        first_episodes(traces, thresholds).to_csv(config.processed("episodes" + kind), index=False)


def load_episodes(name):
    e = pd.read_csv(config.processed(name))
    e = e.assign(onset=e.start_frame / FPS, duration=(e.end_frame - e.start_frame + 1) / FPS)
    return e[e.change.abs() >= config.MIN_RESPONSE_UNITS]


def per_fish(episodes):
    e = episodes[episodes.marking.isin(config.MARKINGS)]
    e = e[e.groupby(["marking", "fish_ID"]).marking.transform("size") >= config.MIN_RECORDINGS_PER_FISH]
    by = e.assign(direction=(e.direction == "enhancing").astype(float)).groupby(["fish_ID", "marking"])
    out = {"direction": by.direction.mean(), "onset": by.onset.median(), "duration": by.duration.median()}
    return {k: v.unstack()[config.MARKINGS] for k, v in out.items()}
