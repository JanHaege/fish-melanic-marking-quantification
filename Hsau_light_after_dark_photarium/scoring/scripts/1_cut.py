"""Cuts a raw recording (three light periods) into one video per light onset, without re-encoding.

    python scripts/1_cut.py RAW.mp4 IEB00811_d1_left OUT_DIR

Writes OUT_DIR/IEB00811_d1_left_rep1.mp4 to _rep3.mp4. Every copied frame is compared with the raw file."""
import argparse
import subprocess
from pathlib import Path

import numpy as np

FPS = 10
ONSETS = 120, 300, 480
BEFORE_ONSET = 125
LENGTH = 800, 800, 750


def run(*command):
    return subprocess.run(command, capture_output=True, check=True).stdout


def brightness(path):
    out = run("ffmpeg", "-v", "error", "-lowres", "3", "-i", path, "-map", "0:v", "-fps_mode", "passthrough", "-vf",
              "scale=48:27", "-pix_fmt", "gray", "-f", "rawvideo", "-")
    return np.frombuffer(out, np.uint8).reshape(-1, 48 * 27).mean(1)


def onsets(light):
    limit = (np.percentile(light, 5) + np.percentile(light, 95)) / 2
    lit = np.flatnonzero((light[1:] > limit) & (light[:-1] <= limit)) + 1
    return [int(lit[np.abs(lit / FPS - t) <= 15].item()) for t in ONSETS]


def checksums(path):
    out = run("ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-c", "copy", "-f", "framemd5", "-").decode()
    return [line.rsplit(",", 1)[-1].strip() for line in out.splitlines() if not line.startswith("#")]


def copy_frames(raw, out, first, last, times, raw_sums):
    step = times[first + 1] - times[first]
    for start in (times[first] - step / 2, times[first] + 0.001, times[first] + step / 4, times[first]):
        run("ffmpeg", "-v", "error", "-y", "-ss", f"{start:.6f}", "-i", raw, "-frames:v", str(last - first), "-map", "0:v",
            "-c", "copy", "-avoid_negative_ts", "make_zero", "-use_editlist", "0", out)
        if checksums(out) == raw_sums[first:last]:
            return
    raise RuntimeError(f"{out}: frames differ from the raw file")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raw")
    p.add_argument("name")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    times = [float(t) for t in run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                                   "-of", "csv=p=0", a.raw).split()]
    sums = checksums(a.raw)
    for i, onset in enumerate(onsets(brightness(a.raw))):
        first = onset - BEFORE_ONSET
        out = a.out / f"{a.name}_rep{i + 1}.mp4"
        copy_frames(a.raw, str(out), first, min(first + LENGTH[i], len(sums)), times, sums)
        print(out)


if __name__ == "__main__":
    main()
