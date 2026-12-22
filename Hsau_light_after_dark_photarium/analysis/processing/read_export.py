import glob
import json
import os

import cv2
import numpy as np
import pandas as pd

import config

FPS = 10.0
WHITE_L, BLACK_L = 97.01, 27.80
Y_MIN, Y_MAX = 100.0 - WHITE_L, 100.0 - BLACK_L

FLANK = ["stripe", "bar", "no_marking"]
FACE = {"iris": "eye", "eyebar": "eyebar"}
MIN_BOXES = 2
MIN_PRESENT = 0.9      # a box position is used if it was scored in at least this share of the frames with a scored flank
FILLED = ["copy", "lk", "procrustes"]


def read(recording, name, **kw):
    return pd.read_csv(os.path.join(recording, name + ".csv"), low_memory=False, float_precision="round_trip", **kw)


def recordings():
    out = []
    for path in sorted(glob.glob(os.path.join(config.EXPORT_DIR, "*", "meta.json"))):
        with open(path) as fh:
            m = json.load(fh)
        out.append((os.path.dirname(path), m))
    return out


def folder(fish, day, side, repetition):
    return os.path.join(config.EXPORT_DIR, f"{fish}_d{day}_{side}_{repetition}")


def full_light(white):
    """From the first to the last frame within 3 gray levels of the white card's most frequent value at light."""
    counts = white[white.between(100, 200)].round().value_counts()
    lit = np.flatnonzero((white - counts[counts >= 10].idxmax()).abs() <= 3)
    return slice(lit[0], lit[-1] + 1)


def kept_boxes(rois):
    """Without the boxes that the scoring flagged for their position and the flank-control boxes that may touch a
    marking (lower row of the centre-posterior field)."""
    lowest = (rois.type == "no_marking") & (rois.field == "center_posterior") & rois.grid.str.endswith("r-3")
    return rois[rois.pos_flag.isna() & ~lowest]


def _field_number(field):
    """Fields counted along the flank from the central bar field (0): negative toward the head, bar fields even."""
    if field.startswith("center"):
        return {"center_anterior": -1, "center_bar": 0, "center_posterior": 1}[field]
    k = int(field.split("_")[1]) + 1
    return -k if field.startswith("anterior") else k


def same_bar_positions(rois):
    """Box position that stays on the same bar in every frame: the field, counted from the bar on which the central
    bar field lies in most frames of the camera side, and the row within it. The scoring sets the central bar field
    in each frame on the bar nearest the middle of the flank crop; in a frame in which that is a neighbouring bar
    (its boxes lie whole bar spacings from their median place along the flank), the fields are counted on from there."""
    number = rois.field.map(_field_number)
    x = (rois.x0 + rois.x1) / 2
    centre = x[number == 0].groupby(rois.frame).median()
    spacing = pd.concat([x[number == 2].groupby(rois.frame).median() - centre,
                         centre - x[number == -2].groupby(rois.frame).median()]).median()
    bars_off = ((centre - centre.median()) / spacing).round()
    number = number + 2 * rois.frame.map(bars_off).fillna(0).astype(int)
    return rois.assign(roi=number.astype(str) + "_" + rois.grid.str[-3:] + "_" + rois.type)


def fill_short_gaps(w):
    """A gap of one frame is filled if two scored frames lie on either side of it, a gap of two frames if three do
    (linear interpolation per box position). Filled values never support another fill."""
    v = w.notna()

    def scored(k, sign):      # the k frames before (sign 1) or after (sign -1) are all scored
        return np.logical_and.reduce([v.shift(sign * i, fill_value=False) for i in range(1, k + 1)])

    one = ~v & scored(2, 1) & scored(2, -1)
    first = (~v & ~v.shift(-1, fill_value=True) & scored(3, 1)
             & np.logical_and.reduce([v.shift(-i, fill_value=False) for i in (2, 3, 4)]))
    return w.where(~(one | first | first.shift(1, fill_value=False)), w.interpolate(limit=2, limit_area="inside"))


def steady_positions(boxes, lit):
    """Mean and number of boxes per lit frame and type, over the box positions scored in at least MIN_PRESENT of the lit
    frames in which the flank was scored, with their short gaps filled. A position that comes and goes would shift the
    mean each time it does."""
    value, n = {}, {}
    for t, b in boxes[boxes.frame.isin(lit)].groupby("type"):
        w = b.pivot(index="frame", columns="roi", values="mean").reindex(lit)
        w = fill_short_gaps(w.loc[:, w.notna().sum() / max(w.notna().any(axis=1).sum(), 1) >= MIN_PRESENT])
        value[t], n[t] = w.mean(axis=1), w.notna().sum(axis=1)
    return pd.DataFrame(value, index=lit), pd.DataFrame(n, index=lit)


def _side(path, m):
    frames = read(path, "frames")
    face = read(path, "face").set_index("frame").reindex(frames.frame)
    flank, n = steady_positions(kept_boxes(same_bar_positions(read(path, "rois"))), frames.frame.iloc[full_light(frames.white_up)].to_numpy())
    flank = flank.where(n >= MIN_BOXES).reindex(index=frames.frame, columns=FLANK)
    d = pd.DataFrame(dict(day=m["day"], video_ID=m["video_ID"], fish_ID=m["fish"], side=m["side"],
                          repetition=m["rep"], frame_nr=frames.frame, white_ref=frames.white_up,
                          black_ref=frames.black_up, movement=frames.movement))
    for t in FLANK:
        d[t] = flank[t].to_numpy()
    for column, marking in FACE.items():
        d[marking] = face[column].to_numpy()
    return d


def load_sides():
    d = pd.concat([_side(path, m) for path, m in recordings()], ignore_index=True)
    if config.SUBSET == "no_rep1":
        d = d[d.repetition != "rep1"]
    if config.SUBSET_EXCLUDE:
        left_out = pd.read_csv(config.SUBSET_EXCLUDE)
        d = d[~pd.MultiIndex.from_frame(d[config.KEYS]).isin(pd.MultiIndex.from_frame(left_out[config.KEYS]))]
    return d.reset_index(drop=True)


def keypoints(columns):
    parts = []
    for path, m in recordings():
        d = read(path, "frames", usecols=["frame"] + columns)
        d.insert(0, "video_ID", m["video_ID"])
        d.insert(0, "day", m["day"])
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def fish_info():
    f = pd.read_csv(config.FISH_INFO, index_col="fish_ID")
    return f.assign(length_cm=f.length_px / config.PX_PER_CM)


def read_frames(video, frames):
    """{frame index: BGR image}; read in order, because seeking in a cut is not frame-exact."""
    cap, got = cv2.VideoCapture(video), {}
    for f in range(max(frames) + 1):
        cap.grab()
        if f in frames:
            got[f] = cap.retrieve()[1]
    cap.release()
    return got
