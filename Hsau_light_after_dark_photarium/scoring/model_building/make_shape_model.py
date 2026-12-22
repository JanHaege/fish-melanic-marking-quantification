"""Mean shape of the 13 keypoints (generalized Procrustes analysis), as in models/shape_model.json. Not needed to run the
scoring; only for another species or other keypoints.

    python model_building/make_shape_model.py "export/*/frames.csv" my_shape_model.json

Uses frames in which a DeepLabCut model found all 13 keypoints."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melanic_scoring.step2_keypoints import EYE, KEYPOINTS, PEDUNCLE, similarity

N_FRAMES, DROP = 20000, 0.10
MIN_HEADING = 0.10


def complete_frames(path):
    d = pd.read_csv(path)
    numbers = [name[:2] for name in KEYPOINTS]
    d = d[d[[f"k{n}_src" for n in numbers]].isin(["model1", "model2"]).all(axis=1)]
    pts = np.stack([d[[f"k{n}_x", f"k{n}_y"]].to_numpy(float) for n in numbers], axis=1)
    to_tail = pts[:, PEDUNCLE] - pts[:, EYE]
    clear = np.abs(to_tail[:, 0]) >= MIN_HEADING * np.median(np.hypot(*to_tail.T)) if len(pts) else []
    pts = pts[clear]
    pts[to_tail[clear, 0] < 0, :, 0] *= -1
    return pts


def unit_size(shapes):
    shapes = shapes - shapes.mean(-2, keepdims=True)
    return shapes / np.sqrt((shapes ** 2).sum((-2, -1), keepdims=True))


def align(shapes):
    shapes = unit_size(shapes)
    mean, weight = shapes[0].copy(), np.ones(len(KEYPOINTS))
    for _ in range(50):
        for i, shape in enumerate(shapes):
            s, r, t = similarity(shape, mean, weight)
            shapes[i] = s * shape @ r.T + t
        before, mean = mean, unit_size(shapes.mean(0))
        if np.sqrt(((mean - before) ** 2).sum()) < 1e-7:
            break
    return mean, shapes


def main(pattern, out):
    frames = np.concatenate([complete_frames(p) for p in sorted(glob.glob(pattern))])
    rng = np.random.default_rng(0)
    frames = frames[rng.choice(len(frames), min(N_FRAMES, len(frames)), replace=False)]
    mean, shapes = align(frames)
    error = ((shapes - mean) ** 2).sum((1, 2))
    frames = frames[error <= np.quantile(error, 1 - DROP)]
    mean, shapes = align(frames)
    weight = 1 / (((shapes - mean) ** 2).sum(2).mean(0) + 1e-6)
    Path(out).write_text(json.dumps(dict(n_frames=len(frames), keypoints=KEYPOINTS, shape=mean.tolist(),
                                         weight=(weight / weight.mean()).tolist()), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
