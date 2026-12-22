import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", message="Exact p-value calculation")


def holm(p):
    return multipletests(np.asarray(p, float), method="holm")[1]


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def wilcoxon(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    r = stats.wilcoxon(d)
    d = d[d != 0]
    ranks = stats.rankdata(np.abs(d))
    return dict(n=len(d), statistic=float(r.statistic), p=float(r.pvalue),
                effect=float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()))


def sign_test(x, ref=0.5):
    d = x[np.isfinite(x)] - ref
    above, below = int((d > 0).sum()), int((d < 0).sum())
    n = above + below
    return dict(n=n, above=above, below=below, p=float(stats.binomtest(above, n, 0.5).pvalue),
                effect=(above - below) / n)


def mann_whitney(a, b):
    r = stats.mannwhitneyu(a, b, alternative="two-sided")
    return dict(statistic=float(r.statistic), p=float(r.pvalue),
                effect=float(2.0 * (r.statistic / (len(a) * len(b))) - 1.0))


def friedman(wide):
    full = wide.dropna()
    r = stats.friedmanchisquare(*[full[c] for c in full])
    k = wide.shape[1]
    return dict(n=len(full), n_dropped=int(wide.notna().any(axis=1).sum()) - len(full), df=k - 1,
                statistic=float(r.statistic), p=float(r.pvalue),
                effect=float(r.statistic / (len(full) * (k - 1))))


def pairwise(wide):
    rows = []
    for a, b in itertools.combinations(wide.columns, 2):
        both = wide[[a, b]].dropna()
        w = wilcoxon(both[a] - both[b])
        rows.append(dict(a=a, b=b, n_pairs=len(both), n_dropped=int(wide[[a, b]].notna().any(axis=1).sum()) - len(both),
                         n_nonzero=w["n"], statistic=w["statistic"], p=w["p"], effect=w["effect"]))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


# Rows of Table S2
NAME = {"stripe": "stripe", "bar": "bars", "eyebar": "lachrymal stripe", "eye": "iris"}


def row(figure, test, a, b, n, name, statistic, p, p_holm=None, effect_name="", effect=None, df=None, note=""):
    return dict(figure=figure, test=test, group_a=a, group_b=b, n=n, statistic_name=name, statistic=statistic, df=df,
                p=p, p_holm=p_holm, effect_name=effect_name, effect=effect, note=note)


def wilcoxon_row(figure, test, a, b, n, w, p_holm=None, note=""):
    return row(figure, f"Wilcoxon signed-rank ({test}, two-sided)", a, b, n, "W", w["statistic"], w["p"], p_holm,
               "rank-biserial r", w["effect"], note=note)


def mann_whitney_row(figure, test, a, b, name_a, name_b, note):
    u = mann_whitney(a, b)
    return row(figure, f"Mann–Whitney U ({test}, two-sided)", name_a, name_b, f"{len(a)} + {len(b)}", "U",
               u["statistic"], u["p"], effect_name="rank-biserial r", effect=u["effect"], note=note)


def friedman_row(figure, wide, note):
    f = friedman(wide)
    return row(figure, "Friedman (repeated measures, fish = blocks, fish with all four markings)",
               "|".join(NAME[m] for m in wide), "", f["n"], "χ²", f["statistic"], f["p"], effect_name="Kendall's W",
               effect=f["effect"], df=f["df"], note=note.format(**f))


def pairwise_rows(figure, wide, note):
    return [wilcoxon_row(figure, "paired by fish", NAME[r["a"]], NAME[r["b"]], r["n_pairs"], r, r["p_holm"],
                         note.format(median_a=wide[r["a"]].median(), median_b=wide[r["b"]].median(), **r))
            for r in pairwise(wide).to_dict("records")]


def sign_rows(figure, wide, note):
    t = {m: sign_test(wide[m].dropna().to_numpy()) for m in wide}
    return [row(figure, "sign test (fraction enhancing vs 0.5, two-sided)", NAME[m], "0.5", x["n"], "n_above_0.5",
                x["above"], x["p"], p, "signed proportion", x["effect"],
                note=note(m, x) + "n = fish whose enhancing share is not exactly 0.5 (ties dropped)")
            for (m, x), p in zip(t.items(), holm([x["p"] for x in t.values()]))]
