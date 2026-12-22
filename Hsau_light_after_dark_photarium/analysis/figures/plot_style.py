import os
import re

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text
from PIL import Image

import config
import read_export as export
from read_export import FPS, Y_MAX, Y_MIN

NAME = {"stripe": "Stripe", "bar": "Bars", "eyebar": "Lachrymal stripe", "eye": "Iris", "no_marking": "Flank control"}
FADING, ENHANCING = "#DDCC77", "#332288"  # background of the direction panels (Figs 3C, S7F)
COLOR = {"stripe": "#0072B2", "bar": "#E69F00", "eyebar": "#CC79A7", "eye": "#56B4E9", "no_marking": "#009E73"}

RISE, FALL, FALL_LINE = "#332288", "#DDCC77", "#9C8A2F"
PHASE_FILL = {"rise": dict(color=RISE, alpha=0.18, lw=0), "fall": dict(color=FALL, alpha=0.45, lw=0)}

# Fonts of the journal
PDF_DPI = 600
MAX_W_MM, MAX_H_MM = 180.0, 210.0
MIN_PT, LETTER_PT = 8.1, 12.0

_savefig, _tight_layout = Figure.savefig, Figure.tight_layout


def _print_scale(fig, tight):
    if tight:
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        pad = mpl.rcParams["savefig.pad_inches"]
        w, h = bb.width + 2 * pad, bb.height + 2 * pad
    else:
        w, h = fig.get_size_inches()
    return min(1.0, MAX_W_MM / (w * 25.4), MAX_H_MM / (h * 25.4))


def raise_fonts(fig, tight=False):
    axes_texts = 0
    for _ in range(4 if tight else 1):
        s = _print_scale(fig, tight)
        fig.canvas.draw()
        on_figure = set(map(id, fig.texts)) | {id(fig._suptitle)}
        changed = 0
        for t in fig.findobj(Text):
            txt = t.get_text().strip()
            if not txt or not t.get_visible():
                continue
            if re.fullmatch(r"[A-Z]", txt) and str(t.get_fontweight()) in ("bold", "700", "heavy"):
                size = LETTER_PT / s if abs(t.get_fontsize() - LETTER_PT / s) > 0.05 else None
            else:
                size = MIN_PT / s if t.get_fontsize() < MIN_PT / s - 1e-6 else None
            if size:
                t.set_fontsize(size)
                changed += 1
                axes_texts += id(t) not in on_figure
        if not changed:
            break
    if axes_texts and hasattr(fig, "_layout_args"):
        args, kwargs = fig._layout_args
        fig.tight_layout(*args, **kwargs)


def _tight_layout_recorded(self, *args, **kwargs):
    self._layout_args = (args, kwargs)
    return _tight_layout(self, *args, **kwargs)


def _savefig_with_pdf(self, fname, *args, **kwargs):
    folder, name = os.path.split(os.path.abspath(fname))
    paper = os.path.normcase(folder) == os.path.normcase(os.path.abspath(config.FIGURES_DIR))
    if paper:
        raise_fonts(self, kwargs.get("bbox_inches") == "tight")
    _savefig(self, fname, *args, **kwargs)
    if paper:
        os.makedirs(config.FIGURES_PDF_DIR, exist_ok=True)
        kwargs["dpi"] = max(kwargs.get("dpi", 0), PDF_DPI)
        _savefig(self, os.path.join(config.FIGURES_PDF_DIR, os.path.splitext(name)[0] + ".pdf"), *args, **kwargs)


def use_journal_fonts():
    """Arial, font sizes raised to the journal's minimum, and a PDF next to every PNG of a paper figure."""
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial"})
    Figure.tight_layout, Figure.savefig = _tight_layout_recorded, _savefig_with_pdf


# Drawing of the fish
def _fit(page_w, page_h, box, w, h):
    x, y, bw, bh = box[0] * page_w, box[1] * page_h, box[2] * page_w, box[3] * page_h
    scale = min(bw / w, bh / h)
    return x, y, bw, bh, w * scale, h * scale


def insert_schematic(figure, box):
    import fitz
    png = os.path.join(config.FIGURES_DIR, figure + ".png")
    drawing = Image.open(config.FISH_SCHEMATIC).convert("RGBA")
    page = Image.open(png).convert("RGBA")
    x, y, bw, bh, w, h = _fit(*page.size, box, *drawing.size)
    w, h = round(w), round(h)
    page.alpha_composite(drawing.resize((w, h), Image.LANCZOS), (round(x + (bw - w) / 2), round(y + (bh - h) / 2)))
    page.convert("RGB").save(png)

    pdf = os.path.join(config.FIGURES_PDF_DIR, figure + ".pdf")
    with fitz.open(pdf) as document:
        sheet = document[0]
        x, y, bw, bh, w, h = _fit(sheet.rect.width, sheet.rect.height, box, *drawing.size)
        x, y = x + (bw - w) / 2, y + (bh - h) / 2
        sheet.insert_image(fitz.Rect(x, y, x + w, y + h), filename=config.FISH_SCHEMATIC)
        document.save(pdf + ".tmp", garbage=3, deflate=True)
    os.replace(pdf + ".tmp", pdf)


# Box plots per marking
LABEL_SIZE = 12


def short_name(marking):
    return NAME[marking].replace("Lachrymal stripe", "Lachrymal\nstripe")


def draw_marking_boxes(ax, wide, xlim, xlabel, title):
    rows = list(range(len(config.MARKINGS), 0, -1))
    values = [wide[m].dropna().to_numpy(float) for m in config.MARKINGS]
    boxes = ax.boxplot(values, positions=rows, widths=0.55, vert=False, patch_artist=True, showfliers=False,
                       medianprops=dict(color="black", lw=1.5), whiskerprops=dict(color="dimgray", lw=1.0),
                       capprops=dict(color="dimgray", lw=1.0))["boxes"]
    rng = np.random.default_rng(0)
    for m, y, v, box in zip(config.MARKINGS, rows, values, boxes):
        box.set(facecolor=COLOR[m], alpha=0.32, edgecolor="dimgray")
        offset = np.zeros(len(v))
        bins = np.round(v / ((xlim[1] - xlim[0]) * 0.018))
        for b in np.unique(bins):
            i = np.flatnonzero(bins == b)
            if len(i) == 1:
                offset[i] = rng.uniform(-0.05, 0.05)
            else:
                spread = min(0.36, 0.05 * (len(i) - 1))
                offset[i[np.argsort(v[i])]] = np.linspace(-spread, spread, len(i))
        ax.scatter(v, y + offset, s=13, color=COLOR[m], edgecolor="black", linewidth=0.3, alpha=0.85, zorder=3)
    ax.set_yticks(rows)
    ax.set_yticklabels([short_name(m) for m in config.MARKINGS], fontsize=LABEL_SIZE - 1, linespacing=0.95)
    for tick, m in zip(ax.get_yticklabels(), config.MARKINGS):
        tick.set_color(COLOR[m])
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=LABEL_SIZE - 2)
    ax.tick_params(axis="y", labelsize=LABEL_SIZE - 1)
    ax.grid(True, alpha=0.25, axis="x")
    ax.set_title(title, fontsize=LABEL_SIZE, color="0.15", loc="left", pad=6, fontweight="bold")


# Recording in Fig. 2 and Movie 1
EXEMPLARY = (4, "IEB00808", "rep3")
VIDEO_SIDE = "right"
EXEMPLARY_MARKINGS = config.MARKINGS + ["no_marking"]


def _exemplary_rows(name):
    return pd.read_csv(config.processed(name), index_col=config.KEYS, low_memory=False).sort_index().loc[EXEMPLARY]


def load_exemplary():
    raw = {}
    for side, d in _exemplary_rows("sides").groupby("side"):
        d = d.sort_values("frame_nr").reset_index(drop=True)
        refs = export.read(export.folder(EXEMPLARY[1], EXEMPLARY[0], side, EXEMPLARY[2]), "frames")
        lit = export.full_light(refs.white_up)
        if side == VIDEO_SIDE:
            onset = lit.start
        white, black = 255.0 - refs.white_up[lit].mean(), 255.0 - refs.black_up[lit].mean()
        raw[side] = Y_MIN + (255.0 - d[EXEMPLARY_MARKINGS][lit].reset_index(drop=True) - white) / (black - white) * (Y_MAX - Y_MIN)
        raw[side].index += 1
    n = min(len(d) for d in raw.values())
    raw = pd.concat([d.loc[:n] for d in raw.values()]).groupby(level=0).mean()

    control = _exemplary_rows("frames")
    control = control[control.marking == "no_marking"].set_index("frame_nr_new").value
    raw[config.MARKINGS] = raw[config.MARKINGS].sub(control - control.median(), axis=0)
    smoothed = _exemplary_rows("frames_ref").pivot(index="frame_nr_new", columns="marking", values="value_kalman")[EXEMPLARY_MARKINGS]
    return raw.assign(time_s=raw.index / FPS), smoothed.assign(time_s=smoothed.index / FPS), onset
