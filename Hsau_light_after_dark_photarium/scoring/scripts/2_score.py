"""Scores cut videos, one after the other. The same command runs on a laptop and on a cluster, on Windows and Linux.

    python scripts/2_score.py cuts/*.mp4 --out export --models path/to/dlc_models

Writes frames.csv, rois.csv, rois_not_scored.csv, face.csv and meta.json to OUT/<recording_id>/. The recording is looked up in
recordings.csv by the name of the video. Recordings that are already finished are skipped, so a stopped run can be
started again with the same command."""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melanic_scoring import recording


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+")
    p.add_argument("--out", type=Path, default=Path("export"))
    p.add_argument("--models", type=Path, default=os.environ.get("DLC_MODELS", recording.REPO / "models" / "dlc"),
                   help="folder with the two DeepLabCut models (default: $DLC_MODELS, else models/dlc)")
    a = p.parse_args()
    # The Windows shells pass "*.mp4" on as it is, Linux shells replace it by the files.
    videos = [Path(v).resolve() for pattern in a.videos for v in sorted(glob.glob(pattern)) or [pattern]]
    c = recording.load_config()
    missing = [m for m in videos + [Path(a.models) / m / "config.yaml" for m in c["dlc_models"]] if not m.exists()]
    if missing:
        p.error("not found: " + ", ".join(map(str, missing)))
    # DeepLabCut uses a graphics card by itself if TensorFlow finds one, else the processor. No setting is needed.
    os.environ["DLC_MODELS"] = str(Path(a.models).resolve())
    table = pd.read_csv(recording.REPO / "recordings.csv")
    for video in videos:
        out = a.out.resolve() / video.stem
        if (out / "meta.json").exists():
            print(f"{video.stem}: already finished")
            continue
        row = table[table.recording_id == video.stem]
        meta = json.loads(row.iloc[0].to_json()) if len(row) else {"recording_id": video.stem}
        recording.run(video, out, meta, c)
        print(f"{video.stem}: finished")


if __name__ == "__main__":
    main()
