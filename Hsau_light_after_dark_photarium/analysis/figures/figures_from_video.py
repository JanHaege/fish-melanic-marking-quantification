import glob
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import config
import read_export as export
from plot_style import COLOR, EXEMPLARY_MARKINGS, NAME, load_exemplary, use_journal_fonts
from read_export import Y_MAX, Y_MIN

sys.path.insert(0, os.path.join(config.SCORING_CODE, "src"))


def cut_path(rid):
    return glob.glob(os.path.join(config.CUTS_DIR, "*", rid + ".mp4"))[0]


def boxes_by_hand(rid):
    d = pd.read_csv(os.path.join(config.SCORING_CODE, "reference_boxes.csv"))
    d = d[d.raw_file_id == rid.rsplit("_", 1)[0]]
    return {r.box: [r.x0, r.y0, r.x1, r.y1] for r in d.itertuples()}


class Cut:
    def __init__(self, rid):
        from melanic_scoring import recording, step1_references
        self.video, self.cfg = cut_path(rid), recording.load_config()
        self.export = os.path.join(config.EXPORT_DIR, rid)
        self.table = export.read(self.export, "frames", index_col="frame")
        self.lit = self.table[self.table.light.astype(bool)]
        self.onset = int(self.lit.index.min())
        self.box = step1_references.find(self.video, boxes_by_hand(rid))["aquarium"]
        self.height = self.box[3] - self.box[1]

    def points(self, f):
        return np.array([[self.table.loc[f, f"k{k:02d}_x"], self.table.loc[f, f"k{k:02d}_y"]] for k in range(1, 14)], float)

    def images(self, frames):
        from melanic_scoring import recording
        x0, y0, x1, y1 = self.box
        want = set(frames)
        for f, img in recording.read_video(self.video):
            if f in want:
                yield f, img[y0:y1 + self.cfg["frames"]["floor"], x0:x1]
            if f >= max(want):
                break

    def crop(self, img, f, color=False):
        """The scoring's crops of an aquarium image: {"fish" / "flank": (crop, keypoints in it)}."""
        from melanic_scoring import step3_crops
        planes = cv2.split(img) if color else [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)]
        made = [step3_crops.make(p, self.points(f), self.height) for p in planes]
        return {name: (np.dstack([m[name][0] for m in made]) if color else made[0][name][0], made[0][name][1])
                for name in ("fish", "flank") if all(m[name][0] is not None for m in made)}


# Fig. 1F
RID_1F, SECONDS = "IEB00813_d4_right_rep3", 35
BGR = {"stripe": (178, 114, 0), "bar": (0, 159, 230), "iris": (233, 180, 86), "eyebar": (167, 121, 204)}
FILL, THICK = 0.40, 3


def shade(img, mask, col, a):
    m = mask > 0
    img[m] = (img[m] * (1 - a) + np.array(col) * a).astype(np.uint8)


def draw_box(img, clip, x0, y0, x1, y1, col):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(m, (x0, y0), (x1 - 1, y1 - 1), 255, -1)
    shade(img, m & clip, col, FILL)
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x1 - 1, y1 - 1), col, THICK, cv2.LINE_AA)
    d = (np.abs(ov.astype(int) - img.astype(int)).sum(2) > 0) & (clip > 0)
    img[d] = ov[d]


def figure_1F():
    from melanic_scoring import step6_eye
    cut = Cut(RID_1F)
    f = cut.onset + 10 * SECONDS
    _, img = next(cut.images([f]))
    crops = cut.crop(img, f)
    (fish, kp), (flank, kp_flank) = crops["fish"], crops["flank"]
    H, W = fish.shape
    # both crops come from the same levelled frame, so a box moves from one to the other by a translation
    dx, dy = np.round(np.nanmedian(kp - kp_flank, 0)).astype(int)

    c = cut.cfg["face"]
    v = export.read(cut.export, "face", index_col="frame").loc[f]
    ellipse = (v.ell_x, v.ell_y, v.ell_a, v.ell_b, v.ell_theta)
    y, x = np.mgrid[0:H, 0:W]
    outer = c["ring"][1] * float(np.sqrt(v.ell_a * v.ell_b))
    ring = ((np.hypot(x - v.ell_x, y - v.ell_y) <= outer)
            & (step6_eye.ellipse_distance(ellipse, x, y) >= c["ring"][0])).astype(np.uint8) * 255
    t = cut.table
    size = np.nanmedian(np.hypot(t.k03_x - t.k01_x, t.k03_y - t.k01_y))
    eyebar = step6_eye.eyebar_region(fish.shape, kp, ellipse, size, v.eyebar_angle, c["eyebar"]).astype(np.uint8) * 255
    eyebar[fish == 0] = 0

    img = cv2.cvtColor(fish, cv2.COLOR_GRAY2BGR)
    shade(img, ring, BGR["iris"], 0.25)
    contours, _ = cv2.findContours(ring, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, BGR["iris"], THICK, cv2.LINE_AA)
    shade(img, eyebar, BGR["eyebar"], 0.45)
    contours, _ = cv2.findContours(eyebar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, BGR["eyebar"], THICK, cv2.LINE_AA)

    clip = np.zeros(fish.shape, np.uint8)
    ys, xs = np.nonzero(flank > 0)
    ys, xs = ys + dy, xs + dx
    ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
    clip[ys[ok], xs[ok]] = 255
    rois = export.read(cut.export, "rois")
    for b in rois[(rois.frame == f) & rois.type.isin(["stripe", "bar"]) & rois.pos_flag.isna()].itertuples():
        draw_box(img, clip, int(b.x0 + dx), int(b.y0 + dy), int(b.x1 + dx), int(b.y1 + dy), BGR[b.type])
    ys, xs = np.nonzero(fish > 0)
    img = img[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5]
    cv2.imwrite(os.path.join(config.FIGURES_DIR, "figure_1F.png"), img)


# Fig. S3A
RID_S3A, FRAME_S3A = "IEB00813_d3_right_rep3", 425
PAD = {"left": 0.10, "right": 0.35, "top": 0.29, "bottom": 0.35}
KEYPOINT_NAMES = ["Eye", "Inner corner of mouth", "Operculum", "Rostral base of dorsal fin", "Forehead", "Upper lip",
                  "Lower lip", "Interopercle rostral end", "Interopercle caudal end", "Rostral base of pelvic fin",
                  "Caudal base of anal fin", "Peduncle", "Caudal base of dorsal fin"]
KEYPOINT_COLORS = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#117733",
                   "#f032e6", "#469990", "#9A6324", "#800000", "#808000", "#000075", "#525252"]


def figure_S3A():
    use_journal_fonts()
    cut = Cut(RID_S3A)
    _, img = next(cut.images([FRAME_S3A]))
    img = img[:cut.height]
    P = cut.points(FRAME_S3A)
    H, W = img.shape[:2]
    sx, sy = np.ptp(P[:, 0]), np.ptp(P[:, 1])
    x0, x1 = int(max(0, round(P[:, 0].min() - PAD["left"] * sx))), int(min(W, round(P[:, 0].max() + PAD["right"] * sx)))
    y0, y1 = int(max(0, round(P[:, 1].min() - PAD["top"] * sy))), int(min(H, round(P[:, 1].max() + PAD["bottom"] * sy)))
    rgb = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    P = P - [x0, y0]

    h, w = rgb.shape[:2]
    img_h, legend_h = 7.0 * h / w, 0.8
    fig_h = img_h + legend_h
    fig = plt.figure(figsize=(7.0, fig_h), dpi=300)
    ax = fig.add_axes([0, legend_h / fig_h, 1, img_h / fig_h])
    ax.imshow(rgb, extent=[0, w, h, 0], interpolation="nearest", aspect="equal")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    disk_pt = max(6.0, 0.038 * max(np.ptp(P[:, 0]), np.ptp(P[:, 1])) * (7.0 / w) * 72.0)
    for i, (x, y) in enumerate(P):
        ax.scatter([x], [y], s=disk_pt ** 2, c=KEYPOINT_COLORS[i], edgecolors="white", linewidths=0.7, zorder=5)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=max(4.0, disk_pt * 0.52), fontweight="bold",
                color="white", zorder=6, path_effects=[pe.withStroke(linewidth=1.1, foreground="black")])
    fs = 8.5
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=fs * 0.9, markerfacecolor=KEYPOINT_COLORS[i],
                          markeredgecolor="white", markeredgewidth=0.6, label=f"{i + 1}. {name}")
               for i, name in enumerate(KEYPOINT_NAMES)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=fs,
               handletextpad=0.3, columnspacing=1.0, labelspacing=0.45, borderaxespad=0.15)
    fig.savefig(config.FIGS3A_PANEL, dpi=300, facecolor="white")


# Fig. S4
BOX_COLOR = {"stripe": "#0072B2", "bar": "#E69F00", "no_marking": "#009E73", "peduncle": "#0072B2"}
RED, GREYX, KP = "#d62728", "#bdbdbd", "#ffd400"
PANELS = [
    ("IEB00807_d2_left_rep2", 425, "front", "Front bar field in front of the first bar (front_field)"),
    ("IEB00797_d4_left_rep1", 275, "rear", "Stripe and flank-control ROIs on the merged rear bars (rear_strip)"),
    ("IEB00813_d2_left_rep1", 379, "control", "Center-posterior lower flank control on the merged rear bars (analysis rule)"),
]


def left_out(b, rule):
    if rule == "control":
        return (b.type == "no_marking") & (b.field == "center_posterior") & (b.grid == "c-1_r-3")
    return b.pos_flag.isin(["rear_strip", "peduncle"] if rule == "rear" else ["front_field"])


def keypoint(ax, x, y, name, dy):
    ax.plot([x], [y], "o", ms=8, mfc=KP, mec="black", mew=0.8, zorder=5)
    ax.annotate(name, (x, y), xytext=(x + 14, y + dy), color="white", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="white", lw=0.8))


def figure_S4():
    from melanic_scoring.step5_flank_boxes import body_of
    fig, axs = plt.subplots(len(PANELS), 1, figsize=(10, 4.4 * len(PANELS)))
    for ax, letter, (rid, f, rule, title) in zip(axs, "ABC", PANELS):
        cut = Cut(rid)
        _, img = next(cut.images([f]))
        flank, kp = cut.crop(img, f)["flank"]
        b = export.read(cut.export, "rois")
        b = b[(b.frame == f) & (b.type != "inter")]
        ax.imshow(flank, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        own = left_out(b, rule)
        other = (b.pos_flag.notna() | left_out(b, "control")) & ~own
        for x, o, ot in zip(b.itertuples(), own, other):
            ax.add_patch(Rectangle((x.x0 - .5, x.y0 - .5), x.x1 - x.x0, x.y1 - x.y0, fill=False, ec=BOX_COLOR[x.type], lw=1.6))
            if o or ot:
                xc, xw = (RED, 2.6) if o else (GREYX, 1.8)
                ax.plot([x.x0 - 3, x.x1 + 3], [x.y0 - 3, x.y1 + 3], color=xc, lw=xw, solid_capstyle="round")
                ax.plot([x.x0 - 3, x.x1 + 3], [x.y1 + 3, x.y0 - 3], color=xc, lw=xw, solid_capstyle="round")
        ys, xs = np.nonzero(flank > 0)
        label = dict(color=KP, fontsize=10, fontweight="bold", va="top")
        if rule == "front":
            kx, ky = kp[9]
            lim = kx + cut.cfg["flank"]["boxes"]["front_margin"] * (xs.max() - xs.min())
            ax.plot([lim, lim], [ys.min(), ys.max()], color=KP, lw=1.6)
            keypoint(ax, kx, ky, "Keypoint 10", -30)
            ax.text(lim + 6, ys.min() + 14, "2% of flank length behind keypoint 10", **label)
        if rule == "rear":
            kx, ky = kp[10]
            body = body_of(flank)
            xi = int(np.clip(round(kx), 0, flank.shape[1] - 1))
            lim = kx - cut.cfg["flank"]["boxes"]["rear_margin"] * body.D[xi]
            ax.plot([kx, kx], [body.top[xi], body.bottom[xi]], color=KP, lw=1.2, ls=(0, (3, 2)))
            ax.plot([lim, lim], [ys.min(), ys.max()], color=KP, lw=1.6)
            keypoint(ax, kx, ky, "Keypoint 11", 34)
            ax.text(lim - 6, ys.min() + 14, "Half the body depth at keypoint 11, in front of it", ha="right", **label)
        ax.set_xlim(xs.min() - 2, xs.max() + 2)
        ax.set_ylim(ys.max() + 14, ys.min() - 2)
        ax.axis("off")
        ax.set_title(f"{letter}  {title}", fontsize=13, loc="left", fontweight="bold")
    h = [Line2D([], [], color=BOX_COLOR["stripe"], lw=1.6, label="Stripe ROI"), Line2D([], [], color=BOX_COLOR["bar"], lw=1.6, label="Bar ROI"),
         Line2D([], [], color=BOX_COLOR["no_marking"], lw=1.6, label="Flank control ROI"),
         Line2D([], [], color=RED, lw=0, marker="x", ms=11, mew=2.6, label="Not scored (this panel's rule)"),
         Line2D([], [], color=GREYX, lw=0, marker="x", ms=10, mew=1.8, label="Not scored (other rules)"),
         Line2D([], [], color=KP, lw=0, marker="o", ms=8, mec="black", label="Keypoint"),
         Line2D([], [], color=KP, lw=1.6, label="Limit of the rule")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(os.path.join(config.FIGURES_DIR, "supplementary_figure_S4.png"), dpi=150)


# Movie 1
FRAME_W, FRAME_H = 1024, 720
VIDEO_H = 440
TRACE_H = FRAME_H - VIDEO_H
DPI = 100
CROP = (775, 1318, 1408, 605)
YLIM = (Y_MIN + 0.2 * (Y_MAX - Y_MIN), Y_MAX)
TRACE_AXES_PX = (108, 34, 656, 180)
SIDEBAR_LEFT, SCHEMATIC_PX_H = 786, 92
MOVIE_FPS, INTRO_S, SPEED = 10, 10, 4
INTRO_TEXT = (r"Response to light stimulus of $\mathit{Haplochromis\ sauvagei}$" + "\n"
              "1 minute of light after 2 minutes darkness\n\n2 stage playback\n1st - 4x\n2nd - 1x")
X264 = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow",
        "-profile:v", "high", "-b:v", "2000k", "-maxrate", "4000k", "-bufsize", "8000k", "-g", str(MOVIE_FPS * 5), "-r", str(MOVIE_FPS),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-an"]


def axes_px(fig, left, top, width, height):
    return fig.add_axes([left / FRAME_W, 1 - (top + height) / TRACE_H, width / FRAME_W, height / TRACE_H])


def trace_panel(raw, processed):
    fig = plt.figure(figsize=(FRAME_W / DPI, TRACE_H / DPI), dpi=DPI)
    fig.patch.set_facecolor("white")
    ax = axes_px(fig, *TRACE_AXES_PX)
    k = raw["time_s"] <= 60
    for m in EXEMPLARY_MARKINGS:
        ax.scatter(raw["time_s"][k], raw[m][k], color=COLOR[m], s=8, alpha=0.25, edgecolors="none", zorder=1)
        ax.plot(processed["time_s"], processed[m], color=COLOR[m], linewidth=1.8, zorder=2)
    ax.set_xlim(0, 60)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("Time (s)", fontsize=15, fontweight="bold", labelpad=2)
    ax.set_ylabel("Anchored marking\nintensity (100 − L*)", fontsize=15, fontweight="bold", labelpad=4, linespacing=1.35)
    ax.set_title("Time series of marking intensity", fontsize=16, fontweight="bold", pad=6)
    ax.tick_params(axis="both", labelsize=14, pad=2)

    x0, w = SIDEBAR_LEFT, FRAME_W - SIDEBAR_LEFT - 8
    img = plt.imread(config.FISH_SCHEMATIC)
    sw = min(w, int(round(SCHEMATIC_PX_H * img.shape[1] / img.shape[0])))
    axs = axes_px(fig, x0 + (w - sw) / 2, 8, sw, SCHEMATIC_PX_H)
    axs.imshow(img, interpolation="antialiased")
    axs.axis("off")
    style = dict(frameon=False, prop=dict(weight="bold", size=14), borderaxespad=0, borderpad=0)
    fig.legend(handles=[Line2D([0], [0], color=COLOR[m], linestyle="", label=NAME[m]) for m in EXEMPLARY_MARKINGS],
               loc="upper left", bbox_to_anchor=(x0 / FRAME_W, 1 - (SCHEMATIC_PX_H + 18) / TRACE_H), handlelength=0,
               handletextpad=0, labelspacing=0.25, labelcolor=[COLOR[m] for m in EXEMPLARY_MARKINGS], **style)
    fig.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor="gray", markeredgecolor="none",
                               markersize=7, linestyle="", label="raw"),
                        Line2D([0], [0], color="gray", linewidth=2.0, label="processed")],
               ncol=2, loc="lower left", bbox_to_anchor=(x0 / FRAME_W, 10 / TRACE_H), handlelength=1.4,
               handletextpad=0.4, columnspacing=1.0, **style)
    fig.canvas.draw()
    panel = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    (xa, ya), (xb, yb) = ax.transData.transform([(0, YLIM[0]), (60, YLIM[1])])
    plt.close(fig)
    y_top, y_bottom = int(round(TRACE_H - yb)), int(round(TRACE_H - ya))

    def at(t):
        out = panel.copy()
        x = int(round((xa + t / 60 * (xb - xa)) * 16))
        cv2.line(out, (x, y_top << 4), (x, y_bottom << 4), (0, 0, 0), thickness=2, lineType=cv2.LINE_AA, shift=4)
        return out
    return at


def video_panel(frame):
    x, y, w, h = CROP
    return cv2.resize(frame[y:y + h, x:x + w], (FRAME_W, VIDEO_H), interpolation=cv2.INTER_AREA)


def text_overlay(*texts):
    fig = plt.figure(figsize=(FRAME_W / DPI, FRAME_H / DPI), dpi=DPI)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FRAME_W)
    ax.set_ylim(FRAME_H, 0)
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    for x, y, s, kw in texts:
        ax.text(x, y, s, color="black", **kw)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba()).astype(np.float32) / 255.0
    plt.close(fig)
    return rgba


def composite(bgr, rgba):
    a = rgba[..., 3:4]
    return np.clip(bgr.astype(np.float32) * (1 - a) + rgba[..., [2, 1, 0]] * 255.0 * a + 0.5, 0, 255).astype(np.uint8)


def white_box(pad, **kw):
    return dict(boxstyle=f"round,pad={pad}", facecolor="white", edgecolor="black", **kw)


def source_frames(start, n):
    cap = cv2.VideoCapture(config.EXEMPLARY_VIDEO)
    for _ in range(start):                       # read in order: seeking in a cut is not frame-exact
        cap.grab()
    for _ in range(n):
        yield cap.read()[1]
    cap.release()


def movie_frames(raw, processed, onset):
    trace = trace_panel(raw, processed)
    time_s = processed["time_s"].to_numpy(float)
    first = cv2.vconcat([video_panel(next(source_frames(onset, 1))), trace(time_s[0])])
    for left in range(INTRO_S, 0, -1):
        ov = text_overlay((FRAME_W / 2, FRAME_H * 0.40, INTRO_TEXT, dict(
            ha="center", va="center", fontsize=20, bbox=white_box(0.8, linewidth=2), linespacing=1.3)),
            (FRAME_W / 2, FRAME_H * 0.84, f"Starts in {left} s", dict(
                ha="center", va="center", fontsize=18, fontweight="bold", bbox=white_box(0.5, linewidth=2))))
        for _ in range(MOVIE_FPS):
            yield composite(first, ov)
    for step, label in ((SPEED, f"{SPEED}× speed"), (1, "1× (real time)")):
        ov = text_overlay((FRAME_W - 14, 14, label, dict(
            ha="right", va="top", fontsize=17, fontweight="bold", bbox=white_box(0.35, linewidth=1.5, alpha=0.85))))
        for i, f in enumerate(source_frames(onset, len(time_s))):
            if i % step == 0:
                yield composite(cv2.vconcat([video_panel(f), trace(time_s[i])]), ov)


def find_ffmpeg():
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def movie_1():
    use_journal_fonts()
    raw, processed, onset = load_exemplary()
    out = os.path.join(config.FIGURES_DIR, "Movie_1.mp4")
    ffmpeg = [find_ffmpeg(), "-y", "-loglevel", "error"]
    with tempfile.TemporaryDirectory() as tmp:
        lossless = os.path.join(tmp, "lossless.mkv")
        pipe = subprocess.Popen(ffmpeg + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FRAME_W}x{FRAME_H}", "-r", str(MOVIE_FPS),
                                          "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", lossless],
                                stdin=subprocess.PIPE)
        for img in movie_frames(raw, processed[processed.time_s <= 60], onset):
            pipe.stdin.write(img.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            sys.exit("ffmpeg failed")
        encode = ffmpeg + ["-i", lossless] + X264 + ["-passlogfile", os.path.join(tmp, "pass")]
        subprocess.run(encode + ["-pass", "1", "-f", "mp4", os.devnull], check=True)
        subprocess.run(encode + ["-pass", "2", "-movflags", "+faststart", out], check=True)
