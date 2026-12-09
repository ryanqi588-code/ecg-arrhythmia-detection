"""Post-hoc: does the gap to the networks come from the features or from the model being linear?

Not pre-specified, and on data already used (SPH, test 9; MIMIC-IV-ECG,
test 18), so it describes; it doesn't test. All models use the released
model's 11 inputs (the 10 named features and p_unmeasured, with the same
fills) and its development data (CPSC crops, PTB-XL, Chapman):
  logistic  - the released model, refitted exactly (checked against its
              published probabilities)
  GAM       - interpretable and non-linear: one cubic spline per feature
              (5 knots at quantiles), added up and passed through a
              logistic link (logistic regression on the spline bases), so each feature's
              effect is a curve that can be plotted
  boosted   - a black box on the same inputs: gradient-boosted trees
              (scikit-learn HistGradientBoostingClassifier, defaults)
Settings were fixed before any were scored, with balanced class weights as
for the logistic model, and nothing was tuned. Compared on AF-vs-PAC ROC
AUC (and SPH AF against all recordings) with the two networks of tests 11
and 18, on the same recordings, with patient-bootstrap 95% intervals of
each difference. It also gives the released model's SPH AF-vs-PAC AUC
against the networks, which the tests reported only for the earlier model
(d8c5ce2); that comparison isn't on fresh data either.

    python afib_nonlinear_posthoc.py   # writes results/afib_nonlinear_posthoc.csv
MIMIC features are computed from the signals once and cached in
data/mimic18_features.csv.
"""

from outputs import write_path      # committed outputs go to rerun/ unless --force
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from af import CLINICAL_FEATURES_12, clinical_features, model_inputs, p_unmeasured
from afib_fa_dev import fit as fit_logistic, with_unmeasured_fix
from afib_pac_dev import prepare
from export_final_model import FEATURES, development_units
from stats import boot_ci

TABLE = pd.read_csv("results/final_af_model.csv").set_index("feature")
MIMIC_CACHE = "data/mimic18_features.csv"
I_II_V1 = [0, 1, 6]
CONTINUOUS = list(range(len(CLINICAL_FEATURES_12)))      # p_unmeasured, last, is binary


def make_gam():
    splines = ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                                         extrapolation="constant"), CONTINUOUS)],
                                remainder="passthrough")
    return make_pipeline(splines, StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000))


def make_boosted():
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=0)


def inputs(df):
    """The 11 inputs as predict.score_features builds them: P-wave columns filled when
    unmeasured, f-wave columns when missing, with the published fill values."""
    d = df.copy()
    d["p_unmeasured"] = [p_unmeasured(r) for r in d.to_dict("records")]
    for c in FEATURES:
        fill, when = TABLE.loc[c, "fill"], str(TABLE.loc[c, "fill_when"])
        if pd.notna(fill):
            d[c] = d[c].where(np.isfinite(d[c].astype(float)), fill)
            if "p_unmeasured" in when:
                d.loc[d.p_unmeasured == 1, c] = fill
    return model_inputs(d, FEATURES)


def _mimic_row(args):
    from afib_mimic_select import MIMIC_DIR, load_mimic
    path, record = args
    sig, fs = load_mimic(f"{MIMIC_DIR}/{path}")
    sig = sig[: int(round(10 * fs))]
    row = clinical_features(sig[:, I_II_V1], fs, False, "multilead", sig)
    return None if row is None else {"record": record, **row}


def mimic18_features():
    if not os.path.exists(MIMIC_CACHE):
        from afib_mimic_select import read_selected
        jobs = [(p, int(p.split("/")[-1])) for p, _, _ in read_selected("mimic18_selected")]
        with ProcessPoolExecutor(4) as pool:
            rows = [r for r in pool.map(_mimic_row, jobs, chunksize=20) if r is not None]
        pd.DataFrame(rows).to_csv(MIMIC_CACHE, index=False)
    return pd.read_csv(MIMIC_CACHE)


def test_sets():
    sph = pd.read_csv("results/afib_sph_test_recordings.csv")
    nets = pd.read_csv("results/compare_probs_sph.csv")[["record", "prob_cnn", "prob_ribeiro"]]
    sph = sph.merge(nets, on="record")
    t18 = pd.read_csv("results/afib_afpac_test_recordings.csv")
    t18 = t18.merge(mimic18_features(), on="record", how="left")
    assert t18[CLINICAL_FEATURES_12[0]].notna().all()
    return {"SPH (test 9)": sph, "MIMIC (test 18)": t18}


if __name__ == "__main__":
    units = prepare(development_units())
    train = units.assign(patient=units.record,
                         p_unmeasured=[p_unmeasured(r) for r in units.to_dict("records")])
    logistic, _ = fit_logistic(train, FEATURES, True)
    tr = with_unmeasured_fix(train, train)[0]
    x_tr, y_tr = model_inputs(tr, FEATURES), tr.af.values
    models = {"logistic": logistic, "GAM": make_gam().fit(x_tr, y_tr), "boosted": make_boosted().fit(x_tr, y_tr)}

    # Development cross-validation (10 folds by recording, as the logistic cutoff): for reference.
    dev = {}
    pac_or_af = (train.af | (train.label == "PAC")).values
    for name, make in [("GAM", make_gam), ("boosted", make_boosted), ("logistic", None)]:
        oof = np.zeros(len(train))
        for fold in np.array_split(np.random.default_rng(0).permutation(train.patient.unique()), 10):
            held = train.patient.isin(fold).values
            a, b = with_unmeasured_fix(train[~held], train[held])
            if make is None:
                m = fit_logistic(train[~held], FEATURES, True)[0]
            else:
                m = make().fit(model_inputs(a, FEATURES), a.af.values)
            oof[held] = m.predict_proba(model_inputs(b, FEATURES))[:, 1]
        dev[name] = (roc_auc_score(train.af, oof), roc_auc_score(train.af[pac_or_af], oof[pac_or_af]))
    print("development, 10-fold out-of-fold AUC (AF vs all, AF vs PAC):",
          {k: tuple(round(x, 4) for x in v) for k, v in dev.items()})

    rows = []
    for set_name, t in test_sets().items():
        x = inputs(t)
        for name, m in models.items():
            t[f"prob_{name}"] = m.predict_proba(x)[:, 1]
        if set_name.startswith("MIMIC"):                  # the released model, as test 18 scored it
            assert np.allclose(t.prob_logistic, t.prob_interp, atol=1e-9)
        else:                                             # the released model via its published table
            from predict import load_model, score_features
            table = load_model()
            pub = [score_features(r, table)["probability"] for r in t.to_dict("records")]
            assert np.allclose(t.prob_logistic, pub, atol=1e-9)
        print(f"{set_name}: refitted logistic reproduces the released model's probabilities: yes")
        subsets = [("AF vs PAC", t.label.isin(["A", "PAC"]).values)]
        if set_name.startswith("SPH"):
            subsets.append(("AF vs all", np.ones(len(t), bool)))
        else:
            subsets.append(("confirmed AF vs PAC", (t.confirmed_af | (t.label == "PAC")).values))
        for what, keep in subsets:
            s = t[keep]
            y, g = (s.label == "A").values, s.patient.astype(str).values
            p = {m: s[f"prob_{m}"].values for m in ["logistic", "GAM", "boosted", "cnn", "ribeiro"]}
            base = {"set": set_name, "comparison": what, "AF": int(y.sum()), "other": int((~y).sum())}
            for m, v in p.items():
                rows.append({**base, "model": m, "AUC": roc_auc_score(y, v)})
            for a, b in [("GAM", "logistic"), ("boosted", "logistic"), ("logistic", "cnn"), ("GAM", "cnn"),
                         ("boosted", "cnn"), ("logistic", "ribeiro"), ("GAM", "ribeiro"), ("boosted", "ribeiro")]:
                pa, pb = p[a], p[b]
                lo, hi = boot_ci(lambda i: roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]), g)
                rows.append({**base, "model": f"{a} - {b}", "AUC": roc_auc_score(y, pa) - roc_auc_score(y, pb),
                             "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    for name, (a_all, a_pac) in dev.items():
        out = pd.concat([out, pd.DataFrame([{"set": "development (10-fold CV)", "comparison": c, "model": name,
                                             "AUC": v} for c, v in [("AF vs all", a_all), ("AF vs PAC", a_pac)]])])
    out.to_csv(write_path("results/afib_nonlinear_posthoc.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
