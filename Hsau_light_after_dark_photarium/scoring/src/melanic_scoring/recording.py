import json
import os
import shutil
import warnings
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import yaml

from . import step1_references, step2_keypoints, step3_crops, step5_flank_boxes, step6_eye
from .step2_keypoints import KEYPOINTS, ShapeModel

REPO = Path(__file__).resolve().parents[2]
warnings.filterwarnings("ignore", "Mean of empty slice|All-NaN slice", RuntimeWarning)


def load_config():
    return yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


def read_video(path):
    cap = cv.VideoCapture(str(path))
    f = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        yield f, image
        f += 1
    cap.release()


def read_aquarium(path, box, floor):
    x0, y0, x1, y1 = box
    for f, image in read_video(path):
        yield f, cv.cvtColor(image[y0:y1 + floor, x0:x1], cv.COLOR_BGR2GRAY)


def measure_frames(video, boxes, image_dir, c):
    x0, y0, x1, y1 = boxes["aquarium"]
    image_dir.mkdir(parents=True, exist_ok=True)
    rows, before = [], None
    for f, image in read_video(video):
        row = {"frame": f, **step1_references.card_means(image, boxes)}
        aquarium, floor = image[y0:y1, x0:x1], image[y1:y1 + c["floor"], x0:x1]
        w = int((x1 - x0) / 2)
        half = [cv.resize(aquarium, (w, int(w / ((x1 - x0) / (y1 - y0)))))]
        if len(floor) >= 2:
            half.append(cv.resize(floor, (w, len(floor) // 2)))
        cv.imwrite(str(image_dir / f"frame_{f:05d}.jpeg"), np.vstack(half))
        gray = cv.resize(cv.cvtColor(aquarium, cv.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        white = next((row[k] for k in ("white_up", "white_right", "white_left") if np.isfinite(row[k])), np.nan)
        flow = (np.nan, np.nan, np.nan)
        if before and not abs(white - before[1]) / max(before[1], white, 1e-6) > c["max_light_change"]:
            v = cv.calcOpticalFlowFarneback(before[0], gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flow = np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2).mean(), v[..., 0].mean(), v[..., 1].mean()
        row.update(flow=float(flow[0]), flow_dx=float(flow[1]), flow_dy=float(flow[2]))
        rows.append(row)
        before = gray, white
    d = pd.DataFrame(rows)
    d["light"] = d.white_up > c["lit"]
    d["movement"] = high_movement(d.flow.to_numpy(), **c["movement"])
    return d


def high_movement(flow, stay, reach):
    out = np.zeros(len(flow), bool)
    above = np.flatnonzero(flow > stay)
    for run in np.split(above, np.flatnonzero(np.diff(above) > 2) + 1):
        if len(run) >= 2 and flow[run].max() >= reach:
            out[run[0]:run[-1] + 1] = True
    return out


def detect_keypoints(image_dir, work, models):
    os.environ.setdefault("DLClight", "True")
    import deeplabcut
    for i, model in enumerate(models, 1):
        deeplabcut.analyze_time_lapse_frames(str(Path(os.environ["DLC_MODELS"]) / model / "config.yaml"), str(image_dir),
                                             frametype=".jpeg", shuffle=1, trainingsetindex=0, save_as_csv=True)
        out, = image_dir.glob("*DLC_*.csv")
        shutil.move(out, work / f"dlc_model{i}.csv")
        for rest in image_dir.glob("*DLC_*"):
            rest.unlink()


def track(video, base, box, work, c):
    x0, y0, x1, y1 = box
    m1, m2 = (step2_keypoints.read_dlc(work / f"dlc_model{i}.csv", len(base), x1 - x0, y1 - y0, c["keypoints"]["min_likelihood"])
              for i in (1, 2))

    def images(wanted):
        return {f: g for f, g in read_aquarium(video, box, c["frames"]["floor"]) if f in wanted}
    return step2_keypoints.run(m1, m2, base.light.to_numpy(bool), base.flow.to_numpy(), ShapeModel(REPO / c["shape_model"]),
                               c["keypoints"], images)


def score_frames(video, base, box, tracked, c):
    pts, source, distance, implausible = tracked
    n = len(pts)
    crop, status, stripe = ["no_keypoints"] * n, [""] * n, [""] * n
    fish, boxes, unscored = {}, [], []
    for f, gray in read_aquarium(video, box, c["frames"]["floor"]):
        if not np.isfinite(pts[f, :, 0]).any():
            continue
        made = step3_crops.make(gray, pts[f], box[3] - box[1])
        image, kp, _ = made["fish"]
        if image is not None:
            fish[f] = image, kp
        image, kp, crop[f] = made["flank"]
        if image is None:
            continue
        if (source[f, step3_crops.FLANK] == "procrustes").any():
            crop[f] = "predicted"
        status[f], stripe[f], found, missing = step5_flank_boxes.score_frame(image, kp, c["flank"])
        boxes += [{"frame": f, **b} for b in found]
        unscored += [{"frame": f, "roi": roi, "reason": why} for roi, why in missing.items()]
    frames = base.assign(crop=crop, flank_status=status, stripe_line=stripe, implausible_keypoints=implausible)
    frames.insert(1, "time", frames.frame / c["fps"])
    k = {}
    for i, name in enumerate(KEYPOINTS):
        k.update({f"k{name[:2]}_x": pts[:, i, 0], f"k{name[:2]}_y": pts[:, i, 1], f"k{name[:2]}_src": source[:, i],
                  f"k{name[:2]}_fill": distance[:, i]})
    rois = pd.DataFrame(boxes)
    rois[["x0", "y0", "x1", "y1"]] = rois.pop("box").tolist()
    faces = pd.DataFrame(step6_eye.score(fish, c["face"]))
    faces = base[["frame"]].merge(faces, how="left", on="frame").fillna({"status": "missing"})
    unscored = pd.DataFrame(unscored, columns=["frame", "roi", "reason"])
    return pd.concat([frames, pd.DataFrame(k)], axis=1), rois, faces, unscored


def run(video, work, meta, c):
    work = Path(work)
    drawn = pd.read_csv(REPO / c["reference_boxes"])
    drawn = drawn[drawn.raw_file_id == meta["recording_id"].rsplit("_rep", 1)[0]]
    boxes = step1_references.find(video, {r.box: [r.x0, r.y0, r.x1, r.y1] for r in drawn.itertuples()})
    images = work / "images"
    base = measure_frames(video, boxes, images, c["frames"])
    if len(base) != meta.get("frames", len(base)):
        raise RuntimeError(f"{video}: {len(base)} of {meta['frames']} frames could be read")
    if not (work / "dlc_model2.csv").exists():
        detect_keypoints(images, work, c["dlc_models"])
    shutil.rmtree(images)
    export(work, meta, c, *score_frames(video, base, boxes["aquarium"], track(video, base, boxes["aquarium"], work, c), c))


def export(work, meta, c, frames, rois, faces, unscored):
    for name, table in (("frames", frames), ("rois", rois), ("face", faces), ("rois_not_scored", unscored)):
        table.to_csv(work / f"{name}.csv", index=False)
    meta = {**meta, "dlc_models": c["dlc_models"], "shape_model": c["shape_model"],
            "boxes_not_scored": unscored.reason.value_counts().to_dict()}
    (work / "meta.json").write_text(json.dumps(meta, indent=1))
