import os
import re

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Font
from scipy import stats

import config
import significance_tests as T
from read_export import FPS, fish_info
from step1_traces import iris_differences, load_depth, load_iris_parts, still_recordings
from step2_change_episodes import load_episodes, per_fish


def test_paling():
    traces = pd.read_csv(config.processed("frames"))
    level = traces.pivot(index=config.KEYS + ["frame_nr_new"], columns="marking", values="value_kalman")
    distance = level[config.MARKINGS].sub(level.no_marking, axis=0).groupby(config.KEYS)
    first, last = (x.groupby("fish_ID").median() for x in (distance.first(), distance.last()))
    pd.concat({"first": first, "last": last}, names=["frame"]).to_csv(config.processed("paling"))

    tests = {m: T.wilcoxon(first[m] - last[m]) for m in config.MARKINGS}
    rows = []
    for (m, w), p in zip(tests.items(), T.holm([w["p"] for w in tests.values()])):
        a, b = first[m], last[m]
        rows.append(T.wilcoxon_row(
            "Fig. 3B", "distance above the flank control, paired by fish", f"{T.NAME[m]} first frame",
            f"{T.NAME[m]} last frame", int((a - b).notna().sum()), w, p,
            f"median {a.median():.1f} vs {b.median():.1f}; median change {(b - a).median():+.1f}; "
            f"fish paler at end {(a > b).sum()}, darker {(a < b).sum()}"))
    pd.DataFrame(rows).to_csv(config.table("paling"), index=False)


def between_markings(figure, wide):
    order = {T.NAME[m]: i for i, m in enumerate(config.MARKINGS)}
    pairs = T.pairwise_rows(figure, wide, "nonzero pairs={n_nonzero}; fish dropped={n_dropped}")
    return [T.friedman_row(figure, wide, "fish dropped (incomplete)={n_dropped}")] + \
        sorted(pairs, key=lambda r: order[r["group_b"]] - order[r["group_a"]])


def test_first_episodes():
    fish = per_fish(load_episodes("episodes_ref"))
    against_half = [dict(r, test="sign test vs 0.5", group_b="", statistic_name="n enhancing")
                    for r in T.sign_rows("Fig. 3C", fish["direction"], lambda m, t: "")]
    rows = between_markings("Fig. 3C", fish["direction"]) + against_half \
        + between_markings("Fig. S9", fish["onset"]) + between_markings("Fig. 3D", fish["duration"])
    pd.DataFrame(rows).to_csv(config.table("first_episodes"), index=False)


# Influence of vertical movement
DURATION = "duration of the first change episode, median per fish"


def kept_episodes(e, keep):
    e = e[keep]
    return e, per_fish(e)


def direction_rows(figure, e, fish, total):
    n = e.marking.value_counts()
    return T.sign_rows(figure, fish["direction"], lambda m, t: (
        f"median fraction {fish['direction'][m].median():.2f}; fish below 0.5={t['below']}; "
        f"traces={n[m]} ({n[m] / total[m]:.0%} kept); "))


def test_vertical_movement():
    """Fig. S7F = check (iv): the direction test of Fig. 3C on the uncorrected traces, with all recordings and without
    the recordings in which the fish moved vertically early in the light period; next to the corrected traces."""
    still = still_recordings()
    corrected, uncorrected = (load_episodes(n) for n in ("episodes_ref", "episodes"))
    is_still = [k in still for k in zip(uncorrected.day, uncorrected.fish_ID, uncorrected.repetition)]
    early = f"without recordings moving ≥ {config.MOVED_CM:g} cm in the first {config.EARLY_MOVEMENT_S:g} s"
    versions = {"corrected, all recordings": corrected, "uncorrected, all recordings": uncorrected,
                f"uncorrected, {early}": uncorrected[is_still]}
    total, rows, curve, per = uncorrected.marking.value_counts(), [], [], []
    for name, e in versions.items():
        kept, fish = kept_episodes(e, np.ones(len(e), bool))
        per.append(fish["direction"].stack().rename("share").reset_index().assign(version=name))
        r = direction_rows(f"Fig. S7F, {name}", kept, fish, total)
        if name != "corrected, all recordings":
            rows += r
        for m, x in zip(config.MARKINGS, r):
            curve.append(dict(version=name, marking=m, median=fish["direction"][m].median(), p_holm=x["p_holm"],
                              n_recordings=kept.groupby(config.KEYS).ngroups, n_fish=fish["direction"][m].notna().sum()))
    pd.DataFrame(rows).to_csv(config.table("vertical_movement"), index=False)
    pd.DataFrame(curve).to_csv(config.processed("movement_thresholds"), index=False)
    pd.concat(per).to_csv(config.processed("movement_thresholds_fish"), index=False)


def test_flank_control_level():
    figure, test = "Text (paling floor): flank control level", "per-fish median flank-control level"
    traces = pd.read_csv(config.processed("frames"))
    per_recording = traces[traces.marking == "no_marking"].groupby(config.KEYS).value_kalman
    per_recording = per_recording.median()[per_recording.size() >= 10]
    d = fish_info().join(per_recording.groupby("fish_ID").median().rename("level"), how="inner")
    r = stats.pearsonr(d.level, d.length_cm)
    males, females = d.level[d.sex == "male"], d.level[d.sex == "female"]
    rows = [T.row(figure, f"Pearson ({test} vs standard length)", "flank control level", "standard length", len(d), "r",
                  r[0], r[1], df=len(d) - 2, note="per-fish medians over recordings"),
            T.mann_whitney_row(figure, test, males, females, "males", "females",
                               f"medians {males.median():.1f} vs {females.median():.1f}; the "
                               f"{(d.sex == 'unknown').sum()} fish of unknown sex left out")]
    pd.DataFrame(rows).to_csv(config.table("flank_control"), index=False)


def test_intraorbital_stripe():
    figure, test = "Fig. S5D: intraorbital stripe - rest of the iris", "per-fish median difference"
    periods, fish = iris_differences(load_iris_parts())
    males, females = fish["male"], fish["female"]
    rows = [T.mann_whitney_row(figure, test, males, females, "males", "females",
                               f"medians {males.median():+.1f} vs {females.median():+.1f} units; recordings "
                               f"{len(periods['male'])} vs {len(periods['female'])}")]
    for name, d in (("males", males), ("females", females)):
        rows.append(T.wilcoxon_row(figure, test + " vs 0", name, "0", len(d), T.wilcoxon(d),
                                   note=f"median {d.median():+.1f} units; {(d < 0).sum()} of {len(d)} fish below 0"))
    pd.DataFrame(rows).to_csv(config.table("intraorbital"), index=False)


# Table S2
PARTS = ["paling", "first_episodes", "phases", "coupling", "vertical_movement", "flank_control",
         "intraorbital", "coupling_checks"]
HEADER = ["Figure", "Test", "Group A", "Group B", "n", "Statistic", "df", "P", "P (Holm)", "Effect size", "Note"]
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def p_text(p):
    if pd.isna(p):
        return None
    if p < 0.001:
        mantissa, exponent = f"{p:.1e}".split("e")
        return f"{mantissa} × 10{str(int(exponent)).translate(SUPERSCRIPT)}"
    if p < 0.01:
        return f"{p:.2g}".ljust(6, "0")
    s = f"{p:.2g}"
    return f"{p:.2f}" if re.fullmatch(r"\d(\.\d)?", s) else s


def table_cells(r):
    decimals = 3 if r.statistic_name == "r" else 1
    return [r.figure, r.test, r.group_a, None if pd.isna(r.group_b) else r.group_b, str(r.n),
            f"{r.statistic_name} = {r.statistic:.{decimals}f}", None if pd.isna(r.df) else f"{r.df:.0f}", p_text(r.p),
            p_text(r.p_holm), None if pd.isna(r.effect) else f"{r.effect_name} = {r.effect:.3f}", r.note]


def write_table_S2():
    table = pd.concat([pd.read_csv(config.table(p), dtype={"n": str}) for p in PARTS], ignore_index=True)
    table.to_csv(config.table("Table_S2"), index=False)
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Table S2"
    sheet.append(HEADER)
    for c in sheet[1]:
        c.font = Font(bold=True)
    for r in table.itertuples():
        sheet.append(table_cells(r))
    sheet.freeze_panes = "A2"
    for column in "ABCDEFGHIJK":
        sheet.column_dimensions[column].width = 24
    book.save(os.path.join(config.TABLES_DIR, "Table_S2.xlsx"))
    print(f"{len(table)} tests")
