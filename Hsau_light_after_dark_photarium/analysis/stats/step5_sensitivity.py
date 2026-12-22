import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Font

import config
from step1_traces import high_movement_recordings
from step4_tests_and_table_S2 import p_text

N_JOBS = 3
FOLDER = os.path.join(config.OUTPUTS, "sensitivity")
MOVING = os.path.join(FOLDER, "high_movement_recordings.csv")
SUBSETS = {
    "no_rep1": ("process_traces", {"MARKING_SUBSET": "no_rep1"}),
    "no_highmove": ("process_traces", {"MARKING_SUBSET_EXCLUDE": MOVING}),
    "below_floor": ("find_episodes", {"MARKING_MIN_RESPONSE": str(config.PALING_FLOOR)}),
    "plateau_low": ("find_episodes", {"MARKING_THRESHOLD": "plateau_low"}),
    "plateau_high": ("find_episodes", {"MARKING_THRESHOLD": "plateau_high"}),
    "uncorrected_still": ("subtract_flank_control", {"MARKING_TRACES": "uncorrected"}),
}
NAMES = ["figure", "test", "group_a", "group_b"]


def run_subset(subset):
    first, settings = SUBSETS[subset]
    out = os.path.join(FOLDER, subset)
    shutil.rmtree(out, ignore_errors=True)
    if first != "process_traces":
        shutil.copytree(config.PROCESSED_DIR, os.path.join(out, "processed_data"))
    command = [sys.executable, os.path.join(config.ROOT, "run_all.py"), "--from", first, "--to", "write_table_S2"]
    with open(os.path.join(config.OUTPUTS, "logs", f"sensitivity_{subset}.log"), "w") as log:
        subprocess.run(command, check=True, env=dict(os.environ, MARKING_OUTPUTS=out, **settings), stdout=log, stderr=log)


def load_table(folder):
    t = pd.read_csv(os.path.join(folder, "tables", "Table_S2.csv"))
    t["p_used"] = t.p_holm.fillna(t.p)
    t[["start", "end"]] = t.group_a.str.extract(r"\[(\d+)-(\d+)s\]").astype(float)
    window = t.group_b.astype(str).str.extract(r"([\d.]+)–([\d.]+) s").astype(float)
    t[["start", "end"]] = t[["start", "end"]].fillna(window.set_axis(["start", "end"], axis=1))
    key = t[NAMES].fillna("").replace({r"\s*\[[^\]]*\]": "", r"\s*\([^)]*\d[^)]*\)": "", r"\d+ high-movement": "high-movement",
                                       r"\s*[\d.]+–[\d.]+ s": ""}, regex=True)
    # coupling is tested in the phases of the more structured marking of a pair, which a check can change (a rise split or
    # renamed): match coupling tests by the pair and the time they cover, not by the phase's name
    t["coupling"] = t.figure.str.contains("coupling|Fig. 5B", case=False)
    key[t.coupling] = key[t.coupling].replace({r"\b(rise|fall)\b\s*": ""}, regex=True)
    t["key"] = key.agg("|".join, axis=1)
    return t


def match_rows(main, sub):
    """Row of sub for every row of main: the same test; for tests of a phase, the phase that overlaps most, as a share of the time both cover (for coupling, a phase
    of the check may serve two phases of the main run)."""
    found = pd.Series(np.nan, index=main.index)
    for key, tests in main.groupby("key"):
        free = sub[sub.key == key]
        for i, t in tests.iterrows():
            if not len(free):
                break
            j = free.index[0]
            if np.isfinite(t.start):
                overlap = (np.minimum(free.end, t.end) - np.maximum(free.start, t.start)) / (np.maximum(free.end, t.end) - np.minimum(free.start, t.start))
                j = overlap.idxmax()
                if not overlap[j] > 0:
                    continue
            found[i] = j
            if not t.coupling:
                free = free.drop(j)
    return found


def compare_with_main_run():
    main = load_table(config.OUTPUTS)
    tables, summary = [], []
    for subset in SUBSETS:
        sub = load_table(os.path.join(FOLDER, subset))
        row = sub.reindex(match_rows(main, sub))
        t = main[NAMES + ["n"]].rename(columns={"n": "n_main"}).assign(
            p_main=main.p_used, group_a_subset=row.group_a.to_numpy(), n_subset=row.n.to_numpy(),
            p_subset=row.p_used.to_numpy(), subset=subset)
        both = t.p_main.notna() & t.p_subset.notna()
        a, b = t.p_main < 0.05, t.p_subset < 0.05
        t["crosses_0.05"] = (a != b).where(both)
        tables.append(t)
        summary.append(dict(subset=subset, tests_main=len(t), tests_compared=both.sum(), not_in_subset=t.p_subset.isna().sum(),
                            crossing_005=(both & (a != b)).sum(), sig_to_ns=(both & a & ~b).sum(), ns_to_sig=(both & ~a & b).sum()))
    summary = pd.DataFrame(summary)
    print(summary.to_string(index=False))
    with pd.ExcelWriter(os.path.join(config.TABLES_DIR, "sensitivity.xlsx")) as book:
        summary.to_excel(book, sheet_name="summary", index=False)
        pd.concat(tables).to_excel(book, sheet_name="all tests", index=False)
    add_columns_to_table_S2(tables)


COLUMNS = {"no_rep1": "P, (i) without the first light period",
           "no_highmove": "P, (ii) without recordings with frequent movement",
           "below_floor": "P, (iii) without small first episodes",
           "plateau_low": "P, (iii) slope thresholds at the lower end",
           "plateau_high": "P, (iii) slope thresholds at the upper end",
           "uncorrected_still": "P, (iv) uncorrected, without early vertical movement"}


# rows that are themselves checks of the main analysis; each sensitivity check changes one choice of the main analysis, so these
# rows are not repeated in it (no check of a check)
CHECK_ROWS = r"Fig\. S7F|-s windows|phases without this fish"


def add_columns_to_table_S2(tables):
    """The P of every test in each sensitivity check (Holm-corrected where the main test is), next to the main test in Table S2;
    bold where the check is on the other side of 0.05, '–' where the check has no such test (e.g. a phase not found), empty for
    rows that are themselves checks."""
    path = os.path.join(config.TABLES_DIR, "Table_S2.xlsx")
    book = openpyxl.load_workbook(path)
    sheet = book.active
    first = sheet.max_column + 1
    for k, t in enumerate(tables):
        column = first + k
        sheet.cell(1, column, COLUMNS[t.subset.iloc[0]]).font = Font(bold=True)
        for i, r in enumerate(t.itertuples(), start=2):
            if pd.Series([r.figure, r.group_a]).astype(str).str.contains(CHECK_ROWS).any():
                continue
            cell = sheet.cell(i, column, "–" if pd.isna(r.p_subset) else p_text(r.p_subset))
            if pd.notna(r.p_subset) and (r.p_main < 0.05) != (r.p_subset < 0.05):
                cell.font = Font(bold=True)
        sheet.column_dimensions[openpyxl.utils.get_column_letter(column)].width = 18
    book.save(path)


def rerun_on_subsets():
    os.makedirs(FOLDER, exist_ok=True)
    traces = pd.read_csv(config.processed("frames_ref"),
                         usecols=config.KEYS + ["marking", "frame_nr_new", "frame_movement_flag"])
    moving = high_movement_recordings(traces[traces.marking == "stripe"])
    moving.to_frame(index=False).to_csv(MOVING, index=False)
    with ThreadPoolExecutor(N_JOBS) as pool:
        list(pool.map(run_subset, SUBSETS))
    compare_with_main_run()
