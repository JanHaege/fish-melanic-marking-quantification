"""Rebuilds the pictures and tables in inputs/ that come from the videos: all, or those named."""
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import read_export as export
from figures_from_video import Cut, cut_path
from figures_S7_to_S11 import FLOOR_INPUTS
from melanic_scoring import step3_crops, step5_flank_boxes
from read_export import Y_MAX, Y_MIN, read_frames

LIP, FAR_POINTS = "k06", ["k04", "k10", "k11", "k12", "k13"]
EYE_SIZE = 0.080
RING_INNER, RING_OUTER = 1.05, 1.9 / 1.10


def body_length(lit):
    d = [np.hypot(lit[k + "_x"] - lit[LIP + "_x"], lit[k + "_y"] - lit[LIP + "_y"]) for k in FAR_POINTS]
    return float(np.nanmedian(np.nanmax(d, axis=0)))


def fish_lengths():
    info = pd.read_csv(config.FISH_INFO)
    rows = []
    for path, m in export.recordings():
        frames = export.read(path, "frames")
        rows.append((m["fish"], body_length(frames[frames.light.astype(bool)])))
    length = pd.DataFrame(rows, columns=["fish", "px"]).groupby("fish").px.mean()
    info.assign(length_px=info.fish_ID.map(length)).to_csv(config.FISH_INFO, index=False)


def photos():
    for r in pd.read_csv(os.path.join(config.INPUTS, "photos.csv")).itertuples():
        img = read_frames(cut_path(r.recording), {r.frame})[r.frame][r.y0:r.y1, r.x0:r.x1]
        cv2.imwrite(os.path.join(config.INPUTS, r.photo + ".png"), img[:, ::-1] if r.mirror else img)


def eye_crops():
    table = os.path.join(config.INPUTS, "eye_crops.csv")
    crops = pd.read_csv(table, usecols=["crop", "recording", "time_s"])
    for rid, d in crops.groupby("recording"):
        cut = Cut(rid)
        face = export.read(cut.export, "face", index_col="frame")
        size = 2 * round(EYE_SIZE * body_length(cut.lit) / 2)
        at = {cut.onset + 10 * t: (i, name) for i, t, name in zip(d.index, d.time_s, d.crop)}
        for f, img in cut.images(at):
            i, name = at[f]
            v, refs = face.loc[f], cut.table.loc[f]
            x, y = int(v.pupil_x), int(v.pupil_y)
            fish = cv2.copyMakeBorder(cut.crop(img, f, color=True)["fish"][0], *[size // 2] * 4, cv2.BORDER_CONSTANT)
            eye = (fish[y:y + size, x:x + size].astype(float) - refs.black_up) / (refs.white_up - refs.black_up) * 255
            cv2.imwrite(os.path.join(config.INPUTS, "eye_crops", name + ".png"), np.clip(eye, 0, 255).astype(np.uint8))
            ring = dict(size_px=size, x=v.ell_x - x + size / 2, y=v.ell_y - y + size / 2, inner_a=RING_INNER * v.ell_a,
                        inner_b=RING_INNER * v.ell_b, theta=v.ell_theta, r_outer=RING_OUTER * np.sqrt(v.ell_a * v.ell_b))
            crops.loc[i, list(ring)] = list(ring.values())
    crops.astype({"size_px": int}).to_csv(table, index=False)


def fig2_anchors():
    cut = Cut("IEB00808_d4_right_rep3")
    face = export.read(cut.export, "face", index_col="frame")
    origin = np.array(cut.box[:2])
    frames = [f for f in cut.lit.index if np.isfinite(cut.points(f)).all()]
    rows = []
    for f, img in cut.images(frames):
        points = cut.points(f)
        angle = step3_crops.axis_angle(points[11], points[0])
        a = np.radians(angle)
        offset = face.loc[f, ["pupil_x", "pupil_y"]].to_numpy(float) - cut.crop(img, f)["fish"][1][0]
        if points[0, 0] > points[11, 0]:
            offset[0] *= -1
        pupil = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ offset + points[0] + origin
        rows.append([f, *(points[0] + origin), *(points[11] + origin), angle, *pupil])
    pd.DataFrame(rows, columns=["frame", "eye_x", "eye_y", "ped_x", "ped_y", "level_deg", "pupil_x", "pupil_y"]).round(2).to_csv(
        os.path.join(config.INPUTS, "fig2_anchors.csv"), index=False)


# Paling floor
N_RECORDINGS, N_LEVELS, EXAMPLE_FISH = 50, 20, "IEB00813"
TYPES = ["stripe", "bar", "no_marking"]


def palest_recordings():
    """Export folder of the side with more lit frames, for the recordings with the lowest flank contrast."""
    t = pd.read_csv(config.processed("frames")).pivot(index=config.KEYS + ["frame_nr_new"], columns="marking",
                                                      values="value_kalman")
    contrast = ((t.stripe + t.bar) / 2 - t.no_marking).groupby(config.KEYS).quantile(0.05)
    for day, fish, repetition in contrast.nsmallest(N_RECORDINGS).index:
        folders = [export.folder(fish, day, side, repetition) for side in ("right", "left")]
        yield fish, max((f for f in folders if os.path.isdir(f)),
                        key=lambda f: export.read(f, "frames").light.sum())


def frame_table():
    rows = []
    for fish, folder in palest_recordings():
        frames, boxes = export.read(folder, "frames"), export.read(folder, "rois")
        lit = frames[frames.light.astype(bool)]
        black = lit.black_up.mean()
        scale = (Y_MAX - Y_MIN) / (lit.white_up.mean() - black)
        boxes = boxes[boxes.pos_flag.isna() & boxes.frame.isin(lit.frame)]
        gray = boxes[boxes.type.isin(TYPES)].pivot_table(index="frame", columns="type", values="mean").dropna()
        if len(gray) < N_LEVELS:
            continue
        order = ((gray.stripe + gray.bar) / 2 - gray.no_marking).sort_values().index
        fields = boxes[boxes.type.isin(["bar", "inter"])].groupby(["frame", "field", "type"])["mean"].mean().unstack().dropna()
        for f in order[np.unique(np.linspace(0, len(order) - 1, N_LEVELS).astype(int))]:
            if f in fields.index.get_level_values("frame"):
                g = gray.loc[f]
                value = (Y_MAX - (g - black) * scale).round(2)
                rows.append(dict(fish=fish, video=os.path.basename(folder), frame=f,
                                 between=round((g.max() - g.min()) * scale, 2), stripe_int=value.stripe, bar_int=value.bar,
                                 ctrl_int=value.no_marking, g2f=scale))
    return pd.DataFrame(rows)


class Search(step5_flank_boxes.Frame):
    """The scoring of a frame that repeats every box search with the opposite aim."""
    found = []
    origin = (0, 0)

    def markings(self, field, names, box):
        Search.origin = box[:2]
        super().markings(field, names, box)


def add(img, kind, dark, light, origin, zone=None):
    row = dict(type=kind, zone=zone)
    for name, (x0, y0, x1, y1) in (("dark", dark), ("light", light)):
        v = step5_flank_boxes.cut(img, (x0, y0, x1, y1))
        v = v[(v > 0) & (v < 255)]
        row[name] = float(v.mean()) if v.size else np.nan
        row.update({f"{name[0]}_x0": x0 + origin[0], f"{name[0]}_y0": y0 + origin[1],
                    f"{name[0]}_x1": x1 + origin[0], f"{name[0]}_y1": y1 + origin[1]})
    Search.found.append(row)


def both_dark(img, allowed, kind, row, darkness, search=step5_flank_boxes.search_dark):
    own = search(img, allowed, kind, row, darkness)
    if kind in TYPES:
        add(img, kind, own, search(255 - img, allowed, kind, row, darkness), Search.origin)
    return own


def both_pale(img, allowed, w, h, c, search=step5_flank_boxes.search_pale):
    own = search(img, allowed, w, h, c)
    other = search(255 - img, allowed, w, h, c)
    if own and other:
        outlines, _ = cv2.findContours(allowed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        add(img, "no_marking", other, own, (0, 0), "|".join(";".join(f"{x} {y}" for x, y in o[:, 0]) for o in outlines))
    return own


def searches_in(cut, f, img):
    Search.found = []
    crop = cut.crop(img, f)
    if "flank" in crop:
        step5_flank_boxes.score_frame(*crop["flank"], cut.cfg["flank"])
    return pd.DataFrame(Search.found)


def paling_floor_inputs():
    step5_flank_boxes.Frame, step5_flank_boxes.search_dark, step5_flank_boxes.search_pale = Search, both_dark, both_pale
    frames = frame_table()
    example = frames[frames.fish == EXAMPLE_FISH].groupby("video").between.agg(np.ptp).idxmax()
    contrast = frames[frames.video == example].set_index("frame").between
    states = {contrast.idxmin(): "pale", contrast.idxmax(): "enhanced"}
    searches, examples = [], []
    for video, d in frames.groupby("video"):
        cut = Cut(video)
        for f, img in cut.images(d.frame):
            found = searches_in(cut, f, img).assign(video=video, frame=f, g2f=d.g2f.iloc[0])
            searches.append(found[found.type == "no_marking"])
            if video == example and f in states:
                examples.append(found.assign(state=states[f]))
        if video == example:
            for f, img in cut.images(states):
                cv2.imwrite(os.path.join(FLOOR_INPUTS, states[f] + ".png"), cut.crop(img, f, color=True)["flank"][0])
    corners = [f"{b}_{c}" for b in "dl" for c in ("x0", "y0", "x1", "y1")]
    for name, table, columns in (("frames", frames.drop(columns="g2f"), None),
                                 ("searches", pd.concat(searches), ["video", "frame", "dark", "light", "g2f"]),
                                 ("example_searches", pd.concat(examples), ["state", "type", "dark", "light", "g2f"] + corners + ["zone"])):
        table.to_csv(os.path.join(FLOOR_INPUTS, name + ".csv"), index=False, columns=columns)


if __name__ == "__main__":
    for step in (fish_lengths, photos, eye_crops, fig2_anchors, paling_floor_inputs):
        if len(sys.argv) == 1 or step.__name__ in sys.argv:
            step()
