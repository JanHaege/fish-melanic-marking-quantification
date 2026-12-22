import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(ROOT, folder) for folder in ("processing", "stats", "figures")]

EXPORT_DIR = os.environ.get("MARKING_EXPORT", os.path.join(ROOT, "data", "export"))
EXEMPLARY_VIDEO = os.environ.get("MARKING_VIDEO", os.path.join(ROOT, "data", "IEB00808_d4_right_rep3.mp4"))
CUTS_DIR = os.environ.get("MARKING_CUTS", os.path.join(ROOT, "data", "cuts"))
SCORING_CODE = os.environ.get("MARKING_SCORING", os.path.join(ROOT, "..", "scoring"))

# Set by stats/step5_sensitivity.py only.
MIN_RESPONSE_UNITS = float(os.environ.get("MARKING_MIN_RESPONSE", "0"))
SUBSET = os.environ.get("MARKING_SUBSET", "")
SUBSET_EXCLUDE = os.environ.get("MARKING_SUBSET_EXCLUDE", "")
THRESHOLD = os.environ.get("MARKING_THRESHOLD", "threshold")  # or plateau_low / plateau_high (sensitivity)
UNCORRECTED = os.environ.get("MARKING_TRACES", "") == "uncorrected"  # sensitivity: no flank-control correction, recordings with early vertical movement left out

TRACE_MAX_FRAMES = 600
GAP_FLAG_MIN_FRAMES = 3
OUTLIER_MIN_DEV_UNITS = 1.0
PALING_FLOOR = 2.5
MOVED_CM = 0.5                       # moved vertically = at least this much within 2 s; steady = less
EARLY_MOVEMENT_S = 10                # check (iv) and Fig. S7F: recordings left out if the fish moved vertically (MOVED_CM within 2 s) in the first 10 s of light
MIN_RECORDINGS_PER_FISH = 3          # a fish enters a test of a marking only with at least this many recordings
PX_PER_CM = 140.75

INPUTS = os.path.join(ROOT, "inputs")
FISH_INFO = os.path.join(INPUTS, "fish_info.csv")
FISH_SCHEMATIC = os.path.join(INPUTS, "drawings", "fish_schematic.png")
FIGS3A_PANEL = os.path.join(INPUTS, "panels", "figS3A.png")

OUTPUTS = os.environ.get("MARKING_OUTPUTS", os.path.join(ROOT, "outputs"))
PROCESSED_DIR = os.path.join(OUTPUTS, "processed_data")
TABLES_DIR = os.path.join(OUTPUTS, "tables")
FIGURES_DIR = os.path.join(OUTPUTS, "figures")
FIGURES_PDF_DIR = os.path.join(FIGURES_DIR, "pdf")

KEYS = ["day", "fish_ID", "repetition"]
MARKINGS = ["stripe", "bar", "eyebar", "eye"]


def processed(name):
    return os.path.join(PROCESSED_DIR, name + ".csv")


def table(name):
    return os.path.join(TABLES_DIR, name + ".csv")


for _d in (PROCESSED_DIR, TABLES_DIR, FIGURES_PDF_DIR):
    os.makedirs(_d, exist_ok=True)
