"""The paper's headline numbers (README.md), computed from results/*.csv.

    python paper_numbers.py            # print each number, its source, and the text it appears as
    python paper_numbers.py --check    # also confirm each text appears in README.md (exit 1 if not)

The paper and the code drift apart when a number is typed by hand (as
"10 vs 11 features" once did). Here each number is computed from the saved
results and formatted the way the README writes it; --check (and
tests/test_paper_numbers.py, run by CI) fails if the README says anything
else. When a number changes, update the README from this output.
Covers the summary, the results table, the conclusion and discussion, and
the headline numbers in each test's section. The detailed tables in each
test's section and in the supplement are typed by hand and not checked here.
"""

import ast
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import pandas as pd

R = "results/"
NUM_WORDS = {17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def p0(x):
    """A percentage without a trailing .0 (100% not 100.0%)."""
    s = f"{100 * x:.1f}"
    return (s[:-2] if s.endswith(".0") else s) + "%"


def neg(x, d=3):
    return f"{x:.{d}f}".replace("-", "−")


def half_up(x, d=1):
    """Round an exact Fraction half up (51/20 = 2.55 -> 2.6), as written by hand; floats would give 2.5."""
    q = Decimal(x.numerator) / Decimal(x.denominator)
    return str(q.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def counts(s):
    """'9.5% (7.3%–12.3%) [51/537]' -> (51, 537)."""
    k, n = re.search(r"\[(\d+)/(\d+)\]", s).groups()
    return int(k), int(n)


def frac(s):
    k, n = counts(s)
    return k / n


def ci(s):
    """'9.5% (7.3%–12.3%) [51/537]' -> '7.3–12.3' style bounds as floats."""
    lo, hi = re.search(r"\(([\d.]+)%–([\d.]+)%\)", s).groups()
    return float(lo), float(hi)


def code_constant(path, name):
    tree = ast.parse(open(path).read())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def numbers():
    out = []

    def add(where, what, text, source):
        out.append({"where": where, "what": what, "text": text, "source": source})

    # ------------------------------------------------------------ the model
    m = pd.read_csv(R + "final_af_model.csv")
    feats = m[~m.feature.isin(["intercept", "cutoff"])]
    add("Approach", "model inputs", f"logistic regression on {len(feats)} named features", "final_af_model.csv")
    cut = float(m.loc[m.feature == "cutoff", "value"].iloc[0])
    add("Footnote 2", "adopted cutoff", f"cutoff {cut:.4f}", "final_af_model.csv")
    add("Footnote 1", "tests 9-11 cutoff", f"cutoff {code_constant('afib_comparison_test.py', 'OUR_CUTOFF_TEST9'):.4f}",
        "afib_comparison_test.py OUR_CUTOFF_TEST9")
    reg = pd.read_csv(R + "registration_check.csv")
    n_tests = max(int(t) for t in reg.test if str(t).isdigit())
    add("Summary", "number of tests", f"The project ran {NUM_WORDS[n_tests]} tests", "registration_check.csv")

    # ------------------------------------------------------------ test 9
    s = pd.read_csv(R + "afib_sph_test.csv").iloc[0]
    c = pd.read_csv(R + "afib_comparison_test.csv").set_index(["set", "model"])
    add("Results table, test 9", "SPH recordings", f"{c.loc[('sph', 'ours'), 'n']:,} ECGs, Shandong", "afib_comparison_test.csv")
    add("Results table, test 9", "sensitivity",
        f"sensitivity **{pct(s.sensitivity)}** (95% CI {100 * s.sens_ci_low:.1f}–{pct(s.sens_ci_high)})", "afib_sph_test.csv")
    add("Results table, test 9", "PAC false alarms", f"**{pct(s.false_alarm_rate_PAC)}** on atrial premature beats",
        "afib_sph_test.csv")
    add("Results table, test 9", "normal false alarms", f"**{pct(s.false_alarm_rate_N)}** on normal ECGs", "afib_sph_test.csv")
    add("Results table, test 9", "AUC", f"normal ECGs; AUC {s.auc:.4f}", "afib_sph_test.csv")

    # ------------------------------------------------------------ test 11
    a = pd.read_csv(R + "afib_comparison_afpac.csv").set_index("model")
    ours, rib, cnn = (a.loc[k, "AF vs PAC AUC"] for k in ["this model", "Ribeiro's network", "same-data CNN"])
    add("Results table, test 11", "AF-vs-PAC AUC (after the test)",
        f"AF-vs-PAC AUC {ours:.4f} against {rib:.4f} for a published deep network and {cnn:.4f} for a CNN",
        "afib_comparison_afpac.csv")
    wrong = a["pairs ranked wrong"]
    add("Results table, test 11", "pairs ranked wrong",
        f"({pct(wrong['this model'])} vs {pct(min(wrong[['Ribeiro' + chr(39) + 's network', 'same-data CNN']]))}",
        "afib_comparison_afpac.csv")
    ratios = a["error ratio, this model / network"].dropna()
    assert all(round(r) == 3 for r in ratios)
    add("Conclusion", "SPH ranking-error ratio", "about three times the ranking errors at SPH", "afib_comparison_afpac.csv")
    pac = {(st, mo): Fraction(*counts(c.loc[(st, mo), "PAC called AF"]))
           for st in ["sph", "ningbo"] for mo in ["ours", "cnn", "ribeiro"]}
    fa_ratio = [pac[st, "ours"] / pac[st, net] for st in ["sph", "ningbo"] for net in ["cnn", "ribeiro"]]
    add("Results table, test 11", "PAC false-alarm ratio",
        f"{half_up(min(fa_ratio))}–{half_up(max(fa_ratio))} times as many false alarms", "afib_comparison_test.csv")
    share = [float(1 / r) for r in fa_ratio]
    add("Discussion", "networks' PAC false alarms as a share",
        f"networks make {round(min(share) * 10) * 10}–{round(max(share) * 10) * 10}% as many PAC", "afib_comparison_test.csv")
    au = {mo: c.loc[("sph", mo), "auc"] for mo in ["ours", "ribeiro", "cnn"]}
    add("Results table, test 11", "overall AUC (pre-specified primary)",
        f"({au['ours']:.4f} vs {au['ribeiro']:.4f} and {au['cnn']:.4f})", "afib_comparison_test.csv")
    d = pd.read_csv(R + "afib_comparison_doctors.csv")
    d = d[d.on == "scored by ours"].set_index("reader")
    k, n = counts(d.loc["model: ours", "sensitivity"])
    add("Results table, doctors", "AF caught", f"best readers ({k} of {n})", "afib_comparison_doctors.csv")
    # The two cardiologists made the gold standard (a third settled their disagreements), so they
    # aren't independent readers and are left out of the comparison.
    humans = [frac(d.loc[r, "specificity"]) for r in ["cardiology_residents", "emergency_residents",
                                                        "medical_students"]]
    add("Results table, doctors", "specificity",
        f"specificity ({pct(frac(d.loc['model: ours', 'specificity']))} vs {pct(min(humans))[:-1]}–{p0(max(humans))})",
        "afib_comparison_doctors.csv")

    # ------------------------------------------------------------ after test 11: ectopy split
    e = pd.read_csv(R + "afib_comparison_ectopy.csv").set_index(["group", "model"])
    only = [pct(frac(e.loc[("PAC only", mo), "PAC called AF"])) for mo in ["this model", "Ribeiro's network", "same-data CNN"]]
    add("Conclusion", "PAC-only false alarms", f"({only[0]} called AF against {only[1]} and {only[2]})",
        "afib_comparison_ectopy.csv")
    vk, vn = counts(e.loc[("PAC+VPC", "this model"), "PAC called AF"])
    nets = {counts(e.loc[("PAC+VPC", mo), "PAC called AF"])[0] for mo in ["Ribeiro's network", "same-data CNN"]}
    assert len(nets) == 1
    add("Conclusion", "mixed ectopy", f"it called {vk} of {vn} such recordings AF, against {nets.pop()} for each network",
        "afib_comparison_ectopy.csv")

    # ------------------------------------------------------------ test 12
    u = pd.read_csv(R + "afib_unmeasured_test.csv").set_index("model")
    n12 = counts(u.loc["final", "AF caught"])[1] + counts(u.loc["final", "non-AF called AF"])[1]
    add("Results table, test 12", "recordings", f"{n12:,} ECGs, CODE-15% part 1", "afib_unmeasured_test.csv")
    add("Results table, test 12", "false alarms",
        f"false alarms {pct(frac(u.loc['final', 'non-AF called AF']))} → **{pct(frac(u.loc['fixed', 'non-AF called AF']))}**",
        "afib_unmeasured_test.csv")
    assert u.loc["final", "AF caught"] == u.loc["fixed", "AF caught"]
    add("Results table, test 12", "sensitivity", f"sensitivity unchanged ({pct(frac(u.loc['fixed', 'AF caught']))})",
        "afib_unmeasured_test.csv")
    add("Results table, test 12", "AUC", f"AUC {u.loc['final', 'auc']:.4f} → {u.loc['fixed', 'auc']:.4f}",
        "afib_unmeasured_test.csv")

    # ------------------------------------------------------------ test 17
    t = pd.read_csv(R + "afib_abstain_test_recordings.csv")
    y, rv = t.label == "A", t.p_unmeasured.astype(bool)
    add("Results table, test 17", "recordings", f"{len(t):,} ECGs, CODE-15% part 3", "afib_abstain_test_recordings.csv")
    add("Results table, test 17", "false calls relabelled", f"{int((rv & ~y & t.adopted).sum())} false AF calls became",
        "afib_abstain_test_recordings.csv")
    add("Results table, test 17", "new flags", f"the cost of {int((rv & ~y & ~t.adopted).sum())} new flags and "
        f"{int((rv & y & t.adopted).sum())} AF calls", "afib_abstain_test_recordings.csv")
    add("Results table, test 17", "recordings needing a look",
        f"recordings needing a human look {int(t.adopted.sum())} → {int((t.abstain | rv).sum())}",
        "afib_abstain_test_recordings.csv")

    # ------------------------------------------------------------ test 18
    f = pd.read_csv(R + "afib_afpac_test.csv").set_index("model")
    df = pd.read_csv(R + "afib_afpac_test_diffs.csv").set_index("comparison")
    naf, npac = counts(f.loc["interpretable", "AF caught"])[1], counts(f.loc["interpretable", "PAC called AF"])[1]
    add("Results table, test 18", "patients", f"{naf + npac} new US patients", "afib_afpac_test.csv")
    add("Results table, test 18", "AF and PAC", f"({naf} AF, {npac} PAC", "afib_afpac_test.csv")
    auc18 = f["AF vs PAC AUC"]
    add("Results table, test 18", "AUCs", f"AUC {auc18['interpretable']:.4f} against {auc18['CNN']:.4f} (CNN) and "
        f"{auc18['Ribeiro']:.4f} (Ribeiro)", "afib_afpac_test.csv")
    dc, dr = df.loc["interpretable - CNN"], df.loc["interpretable - Ribeiro"]
    add("Results table, test 18", "AUC differences (primary)",
        f"{neg(dc['diff'], 4)} (95% CI {neg(dc.lo, 4)} to {neg(dc.hi, 4)}) and {neg(dr['diff'], 4)} "
        f"({neg(dr.lo, 4)} to {neg(dr.hi, 4)})",
        "afib_afpac_test_diffs.csv")
    r18 = f["error ratio, interpretable / network"].dropna()
    assert len({round(x, 1) for x in r18}) == 1
    add("Results table, test 18", "ranking-error ratio", f"{r18.iloc[0]:.1f} times the ranking errors here",
        "afib_afpac_test.csv")
    add("Conclusion", "ranking-error ratio", f"({r18.iloc[0]:.1f} times the ranking errors)", "afib_afpac_test.csv")
    add("Discussion", "ranking-error ratio range", f"{r18.iloc[0]:.1f}–3 times as often", "afib_afpac_test.csv, afib_comparison_afpac.csv")
    # The model's actual output: "needs review" is no call (the pre-specified rates counted it by probability).
    fa18 = [pct(frac(f.loc[mo, "output: PAC called AF"])) for mo in ["interpretable", "CNN", "Ribeiro"]]
    rv18 = pct(frac(f.loc["interpretable", "output: PAC needs review"]))
    add("Results table, test 18", "PAC called AF (model output)",
        f"PAC called AF {fa18[0]} against {fa18[1]} and {fa18[2]} (the adopted model's output; {rv18} more",
        "afib_afpac_test.csv")
    out18 = lambda col: [pct(frac(f.loc[mo, col])) for mo in ["interpretable", "CNN", "Ribeiro"]]
    add("Test 18", "PAC called AF row", "| PAC called AF (model's output) | {} | {} | {} |".format(*out18("output: PAC called AF")),
        "afib_afpac_test.csv")
    add("Test 18", "AF called AF row", "| AF called AF (model's output) | {} | {} | {} |".format(*out18("output: AF called AF")),
        "afib_afpac_test.csv")
    add("Test 18", "needs review row", "| Needs review, no call (AF / PAC) | {} / {} |".format(
        pct(frac(f.loc["interpretable", "output: AF needs review"])), rv18), "afib_afpac_test.csv")
    reg = [f"{pct(frac(f.loc[mo, 'PAC called AF']))} / {pct(frac(f.loc[mo, 'AF caught']))}" for mo in ["interpretable", "CNN", "Ribeiro"]]
    add("Test 18", "pre-specified row", "| As pre-specified, probability ≥ cutoff (PAC called AF / AF caught) | {} | {} | {} |".format(*reg),
        "afib_afpac_test.csv")
    nconf = int(re.search(r"confirmed AF \((\d+)\)", " ".join(df.index)).group(1))
    add("Test 18", "confirmed AF", f"the {nconf} AF recordings confirmed", "afib_afpac_test_diffs.csv")
    # ------------------------------------------------------------ after the tests: features or linearity?
    ph = pd.read_csv(R + "afib_nonlinear_posthoc.csv")
    sg = lambda x: ("+" if x > 0 else "") + neg(x, 4)
    def get(st, cmp, m):
        return ph[(ph.set == st) & (ph.comparison == cmp) & (ph.model == m)].iloc[0]
    models = ["logistic", "GAM", "boosted", "cnn", "ribeiro"]
    rows = {"Development (10-fold CV)": ("development (10-fold CV)", "AF vs PAC", models[:3]),
            "SPH, test 9 (671 AF, 537 PAC)": ("SPH (test 9)", "AF vs PAC", models),
            "MIMIC-IV-ECG, test 18 (979 AF, 1971 PAC)": ("MIMIC (test 18)", "AF vs PAC", models),
            "MIMIC, confirmed AF only (159 AF)": ("MIMIC (test 18)", "confirmed AF vs PAC", models)}
    for label, (st, cmp, ms) in rows.items():
        cells = [f"{get(st, cmp, m).AUC:.4f}" for m in ms] + [""] * (5 - len(ms))
        add("Features or linearity", label, f"| {label} | " + " | ".join(cells) + " |", "afib_nonlinear_posthoc.csv")
    lc, lr = get("SPH (test 9)", "AF vs PAC", "logistic - cnn"), get("SPH (test 9)", "AF vs PAC", "logistic - ribeiro")
    a_ = {m: get("SPH (test 9)", "AF vs PAC", m).AUC for m in ["logistic", "cnn", "ribeiro"]}
    add("Which model", "released model's SPH AF-vs-PAC AUC",
        f"is {a_['logistic']:.4f} against the networks' {a_['cnn']:.4f} (CNN) and {a_['ribeiro']:.4f} (Ribeiro), "
        f"differences {neg(lc.AUC, 4)} (95% CI {neg(lc.lo, 4)} to {sg(lc.hi)}) and {neg(lr.AUC, 4)} "
        f"({neg(lr.lo, 4)} to {sg(lr.hi)})", "afib_nonlinear_posthoc.csv")
    ratios = [(1 - a_["logistic"]) / (1 - a_[m]) for m in ["cnn", "ribeiro"]]
    assert all(1.75 <= r < 2.5 for r in ratios), ratios          # "about twice"
    assert lc.hi > 0 and lr.hi > 0                                # "both differences' intervals include 0"
    add("Which model", "released model's SPH ranking-error ratio", "the point estimates are about twice the ranking errors, against about three times",
        "afib_nonlinear_posthoc.csv")
    bl, bc = get("MIMIC (test 18)", "AF vs PAC", "boosted - logistic"), get("MIMIC (test 18)", "AF vs PAC", "boosted - cnn")
    add("Features or linearity", "boosted trees on test 18",
        f"boosted trees are {bl.AUC:.4f} above the logistic model (95% CI {neg(bl.lo, 4)} to {sg(bl.hi)}) and still "
        f"{-bc.AUC:.4f} below the CNN ({neg(bc.lo, 4)} to {neg(bc.hi, 4)})", "afib_nonlinear_posthoc.csv")
    gl = get("MIMIC (test 18)", "AF vs PAC", "GAM - logistic")
    add("Features or linearity", "GAM on test 18", f"the GAM is {-gl.AUC:.4f} below the logistic model",
        "afib_nonlinear_posthoc.csv")

    # ------------------------------------------------------------ after the tests: CNN seeds 1-5
    sd = pd.read_csv(R + "afib_cnn_seeds.csv")
    sd = sd[sd.seed > 0]
    t18 = sd[sd.comparison == "test 18: MIMIC, AF vs PAC"]
    c15 = sd[sd.comparison == "test 11: code15, AF vs all"]
    add("CNN seeds", "test 18 CNN AUC range", f"AF-vs-PAC AUCs of {t18['CNN AUC'].min():.4f}–{t18['CNN AUC'].max():.4f}",
        "afib_cnn_seeds.csv")
    assert (t18.hi < 0).all()                                     # "every interval below 0"
    add("CNN seeds", "test 18 gap range", f"between {neg(t18.difference.max(), 4)} and {neg(t18.difference.min(), 4)}",
        "afib_cnn_seeds.csv")
    add("CNN seeds", "CODE-15% gap range", f"(seeds 1–5: {neg(c15.difference.max(), 4)} to {neg(c15.difference.min(), 4)})",
        "afib_cnn_seeds.csv")
    n_excl = int((c15.hi < 0).sum())
    add("CNN seeds", "CODE-15% intervals excluding 0", f"{['no', 'one', 'two', 'three', 'four', 'five'][n_excl]} of the five intervals excluding 0",
        "afib_cnn_seeds.csv")

    # The README says how many numbers this checks; check that too, so it can't go stale.
    cost = pd.read_csv("results/compute_cost.csv").set_index("model")
    cell = lambda col, f: " | ".join(f(cost.loc[m, col]) for m in ["logistic", "cnn", "ribeiro"])
    add("Computational cost", "parameters", "| Fitted parameters | " + cell("parameters", lambda v: f"{int(v):,}") + " |",
        "compute_cost.csv")
    add("Computational cost", "time per ECG", "| Time per ECG, median (95th percentile) | "
        + " | ".join(f"{cost.loc[m, 'median_ms']:.0f} ms ({cost.loc[m, 'p95_ms']:.0f} ms)" for m in ["logistic", "cnn", "ribeiro"]) + " |",
        "compute_cost.csv")
    add("Running it", "count of checked numbers", f"its {len(out)} headline numbers", "paper_numbers.py")
    return pd.DataFrame(out)


def check(readme_text, n=None):
    """numbers() with an 'in README' column: is each text in readme_text (line breaks ignored)?"""
    n = numbers() if n is None else n.copy()
    readme = re.sub(r"\s+", " ", readme_text)
    n["in README"] = [re.sub(r"\s+", " ", x) in readme for x in n.text]
    return n


if __name__ == "__main__":
    n = check(open("README.md").read())
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    print(n[["where", "what", "text", "source", "in README"]].to_string(index=False))
    missing = n[~n["in README"]]
    print(f"\n{len(n)} numbers; {len(n) - len(missing)} found in README.md as written")
    if "--check" in sys.argv and len(missing):
        print("NOT FOUND:\n" + "\n".join(f"  {r.where} / {r.what}: {r.text!r}" for r in missing.itertuples()))
        sys.exit(1)
