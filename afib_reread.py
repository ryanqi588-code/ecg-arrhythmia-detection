"""A cardiologist's blinded re-read of test 18: plan, sample, reading packet and analysis.

Test 18 confirmed the AF-vs-PAC gap on the ECG machine's labels only. This
re-reads a random sample of its recordings so the comparison can be
repeated on a cardiologist's labels. Everything below is fixed in this file
and the sample is committed before any recording is read. The plan was
made after test 18's results were known (results 36e30aa, 19 Nov 2026;
plan 72ad448, 9 Dec 2026; second reader added before any reading), so it
is pre-specified for the readings, not for test 18.

Sample. From test 18's 2950 scored recordings (979 machine-labelled AF,
1971 machine-labelled PAC, one per patient), 150 drawn at random from each
machine label (seed 18), 300 in all. Not chosen by model output or by
where the models disagree, which would bias the comparison.
Second reader: 100 of the 300 (50 per machine label, drawn at random,
seed 19) are read again by a second cardiologist, independently and
blinded to the first reader's readings, with their own IDs (S001-S100)
and reading order, so the two readers' agreement can be reported.

Reading. Each recording is shown as a standard 12-lead ECG (3 x 4 at
25 mm/s and 10 mm/mV, with a 10 s lead II rhythm strip), named only by a
reading ID (R001-R300) in a random order. The reader sees no machine
statement, model output, patient detail or record number, and doesn't
know how many of each label were drawn. For each ECG the reader fills in
reading_form.csv:
  rhythm      - AF | atrial flutter | sinus rhythm with PACs | sinus rhythm |
                other | can't interpret
  confidence  - certain | probable
  comment     - optional
The reader should not look at this repository, which holds the key, until
the readings are returned.

Analysis (fixed now; run with `analyse` once the form is filled in):
  Reference: AF = the reader's "AF"; PAC = "sinus rhythm with PACs".
  Every other reading (flutter, sinus without PACs, other, can't
  interpret) is left out and counted.
  Primary: AF-vs-PAC ROC AUC of this model (the released model's
  probability, as in test 18) minus each network's (CNN, Ribeiro), on the
  reader's labels. Each recording is weighted by the inverse of its
  machine-label sampling fraction (979/150 or 1971/150), so the estimate
  refers to all of test 18's recordings. 95% interval by bootstrap
  resampling within each machine-label stratum (2000 resamples, seed 0).
  The gap is "confirmed on cardiologist labels" if the interval's upper
  bound is below 0 against both networks, as in test 18.
  Secondary: the share of machine AF the reader calls AF (and of machine
  PAC the reader calls sinus with PACs), with Wilson intervals; the same
  AUC differences unweighted, and on "certain" readings only.
  Agreement (the 100 read twice): percent agreement and Cohen's kappa,
  for AF against everything else and over all six rhythm categories,
  with 95% intervals by bootstrap (2000 resamples, seed 0). The first
  reader's readings stay the reference for the primary analysis whatever
  the agreement; there is no adjudication.
With 150 per label the interval will be wide; a result that includes 0
won't show the gap is absent.

    python afib_reread.py sample     # writes results/reread_sample.csv (commit it before reading)
    python afib_reread.py export     # writes reread_packet/reader1/ and reread_packet/reader2/
    python afib_reread.py analyse reread_packet/reader1/reading_form.csv [reread_packet/reader2/reading_form.csv]
reread_packet/ is gitignored: give each reader only their own folder.
MIMIC-IV-ECG is open access under the Open Database License (ODbL 1.0);
the images are works produced from it, and each packet carries the
notice and citation the licence and PhysioNet ask for.
"""

from outputs import write_path      # committed outputs go to rerun/ unless --force
import os
import sys

import numpy as np
import pandas as pd

SAMPLE = "results/reread_sample.csv"
PACKET = "reread_packet"
N_PER_LABEL = 150
SEED = 18
N2_PER_LABEL = 50               # second reader
SEED2 = 19
NOTICE = ("These ECGs contain information from MIMIC-IV-ECG (Gow et al. 2023, PhysioNet, "
          "https://doi.org/10.13026/4nqg-sb35), which is made available under the Open Database License (ODbL) v1.0: "
          "https://opendatacommons.org/licenses/odbl/1-0/\n")
RHYTHMS = ["AF", "atrial flutter", "sinus rhythm with PACs", "sinus rhythm", "other", "can't interpret"]
MODELS = {"interpretable": "prob_interp", "CNN": "prob_cnn", "Ribeiro": "prob_ribeiro"}
LEAD_GRID = [["I", "AVR", "V1", "V4"], ["II", "AVL", "V2", "V5"], ["III", "AVF", "V3", "V6"]]


def sample():
    t = pd.read_csv("results/afib_afpac_test_recordings.csv")
    paths = {int(p.split("/")[-1]): p for p, _, _ in (l.split() for l in open("results/mimic18_selected.txt"))}
    rng = np.random.default_rng(SEED)
    parts = []
    for label in ["A", "PAC"]:
        pool = t[t.label == label].sort_values("record")
        parts.append(pool.iloc[np.sort(rng.choice(len(pool), N_PER_LABEL, replace=False))]
                     .assign(stratum_size=len(pool)))
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)   # reading order
    s.insert(0, "reading_id", [f"R{i + 1:03d}" for i in range(len(s))])
    s["path"] = s.record.map(paths)
    s = s[["reading_id", "record", "patient", "path", "label", "stratum_size"]].rename(columns={"label": "machine_label"})
    # The second reader: 50 per machine label from the 300, in a reading order of their own.
    rng2 = np.random.default_rng(SEED2)
    pick = np.concatenate([rng2.choice(np.flatnonzero((s.machine_label == lab).values), N2_PER_LABEL, replace=False)
                           for lab in ["A", "PAC"]])
    s["reader2_id"] = ""
    s.loc[rng2.permutation(pick), "reader2_id"] = [f"S{i + 1:03d}" for i in range(len(pick))]
    s.to_csv(write_path(SAMPLE), index=False)
    print(s.machine_label.value_counts().to_dict(), "written to", SAMPLE,
          "; second reader:", s[s.reader2_id != ""].machine_label.value_counts().to_dict())


def plot_ecg(sig, fs, out):
    """Standard 12-lead layout: 3 x 4 (2.5 s each) and a 10 s lead II strip, 25 mm/s, 10 mm/mV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from af import LEADS_12
    n = int(10 * fs)
    sig = np.nan_to_num(sig[:n])
    t = np.arange(len(sig)) / fs
    fig, ax = plt.subplots(figsize=(11.0, 8.5), dpi=150)            # 250 mm x 200 mm of paper at scale
    width_mm, height_mm = 250, 170
    ax.set_xlim(0, width_mm), ax.set_ylim(0, height_mm), ax.set_aspect("equal"), ax.axis("off")
    for x in np.arange(0, width_mm + 0.1, 1):
        ax.axvline(x, color="#f4c7c7" if x % 5 else "#e58a8a", lw=0.3 if x % 5 else 0.6, zorder=0)
    for y in np.arange(0, height_mm + 0.1, 1):
        ax.axhline(y, color="#f4c7c7" if y % 5 else "#e58a8a", lw=0.3 if y % 5 else 0.6, zorder=0)
    q = int(2.5 * fs)
    for row, leads in enumerate(LEAD_GRID):
        base = height_mm - 25 - row * 35
        for col, lead in enumerate(leads):
            seg = slice(col * q, (col + 1) * q)
            y = sig[seg, LEADS_12.index(lead)]
            ax.plot(col * 62.5 + (t[seg] - t[seg][0]) * 25, base + 10 * (y - np.median(y)), "k", lw=0.6)
            ax.text(col * 62.5 + 1, base + 9, lead.replace("AV", "aV"), fontsize=8)
    y = sig[:, LEADS_12.index("II")]
    ax.plot(t * 25, 22 + 10 * (y - np.median(y)), "k", lw=0.6)
    ax.text(1, 31, "II", fontsize=8)
    ax.text(width_mm, -4, "25 mm/s, 10 mm/mV", fontsize=7, ha="right")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def export():
    from afib_mimic_select import MIMIC_DIR, load_mimic
    s = pd.read_csv(SAMPLE, keep_default_na=False)
    for reader, col in [("reader1", "reading_id"), ("reader2", "reader2_id")]:
        k = s[s[col] != ""].sort_values(col)
        out = f"{PACKET}/{reader}"
        os.makedirs(out, exist_ok=True)
        for r in k.itertuples():
            sig, fs = load_mimic(f"{MIMIC_DIR}/{r.path}")
            plot_ecg(sig, fs, f"{out}/{getattr(r, col)}.png")
        k[[col]].rename(columns={col: "reading_id"}).assign(rhythm="", confidence="", comment="").to_csv(
            f"{out}/reading_form.csv", index=False)
        with open(f"{out}/INSTRUCTIONS.txt", "w") as f:
            f.write(f"For each ECG ({k[col].iloc[0]}.png ...), fill in its row of reading_form.csv:\n"
                    f"  rhythm: one of {' | '.join(RHYTHMS)}\n"
                    "  confidence: certain | probable\n  comment: optional\n"
                    "Each image is a 10 s 12-lead ECG at 25 mm/s and 10 mm/mV. Please read each on its own merits, "
                    "without discussing them with anyone else reading this set.\n\n" + NOTICE)
        print(f"{len(k)} ECGs and reading_form.csv written to {out}/")


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def agreement(form1_path, form2_path):
    s = pd.read_csv(SAMPLE, keep_default_na=False)
    f1 = pd.read_csv(form1_path).rename(columns={"rhythm": "r1"})
    f2 = pd.read_csv(form2_path).rename(columns={"reading_id": "reader2_id", "rhythm": "r2"})
    d = s.merge(f1[["reading_id", "r1"]], on="reading_id").merge(f2[["reader2_id", "r2"]], on="reader2_id")
    assert len(d) == 2 * N2_PER_LABEL and d.r2.notna().all(), "second reader's form incomplete"
    print("reader 1 by reader 2:")
    print(pd.crosstab(d.r1, d.r2).to_string())
    rng = np.random.default_rng(0)
    rows = []
    for what, a, b in [("AF vs everything else", (d.r1 == "AF").values, (d.r2 == "AF").values),
                       ("all six categories", d.r1.values, d.r2.values)]:
        boots = [(np.mean(a[i] == b[i]), kappa(a[i], b[i])) for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
        lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)
        rows.append({"agreement": what, "n": len(d), "percent agreement": np.mean(a == b), "pa lo": lo[0], "pa hi": hi[0],
                     "kappa": kappa(a, b), "kappa lo": lo[1], "kappa hi": hi[1]})
    out = pd.DataFrame(rows)
    out.to_csv(write_path("results/afib_reread_agreement.csv"), index=False)
    print(out.round(3).to_string(index=False))


def analyse(form_path):
    from sklearn.metrics import roc_auc_score
    from stats import wilson
    s = pd.read_csv(SAMPLE)
    t = pd.read_csv("results/afib_afpac_test_recordings.csv")[["record"] + list(MODELS.values())]
    form = pd.read_csv(form_path)
    bad = set(form.rhythm.dropna()) - set(RHYTHMS)
    assert not bad and form.rhythm.notna().all(), f"unfilled or unknown rhythms: {bad or 'blank rows'}"
    d = s.merge(form, on="reading_id").merge(t, on="record")
    print("reader's rhythm by machine label:")
    print(pd.crosstab(d.rhythm, d.machine_label).to_string())
    for m, r in [("A", "AF"), ("PAC", "sinus rhythm with PACs")]:
        k = d[d.machine_label == m]
        lo, hi = wilson(int((k.rhythm == r).sum()), len(k))
        print(f"machine {m}: reader says {r} in {(k.rhythm == r).mean():.1%} ({lo:.1%}-{hi:.1%}) of {len(k)}")
    keep = d[d.rhythm.isin(["AF", "sinus rhythm with PACs"])].reset_index(drop=True)
    print(f"left out (other readings): {len(d) - len(keep)}")
    y = (keep.rhythm == "AF").values
    w = (keep.stratum_size / keep.groupby("machine_label").record.transform("size")).values
    strata = keep.machine_label.values
    rng = np.random.default_rng(0)

    def boot(fn):
        vals = []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(np.flatnonzero(strata == g), (strata == g).sum()) for g in ["A", "PAC"]])
            if 0 < y[idx].sum() < len(idx):
                vals.append(fn(idx))
        return np.percentile(vals, [2.5, 97.5])

    rows = []
    for subset, sel in [("all", np.ones(len(keep), bool)), ("certain only", (keep.confidence == "certain").values)]:
        for weighted in [True, False]:
            idx0 = np.flatnonzero(sel)
            ww = w if weighted else np.ones(len(w))
            auc = lambda col, i: roc_auc_score(y[i], keep[col].values[i], sample_weight=ww[i])
            for net in ["CNN", "Ribeiro"]:
                a, b = MODELS["interpretable"], MODELS[net]
                diff = auc(a, idx0) - auc(b, idx0)
                lo, hi = boot(lambda i: auc(a, i[sel[i]]) - auc(b, i[sel[i]]))
                rows.append({"subset": subset, "weighted": weighted, "comparison": f"interpretable - {net}",
                             "AF": int(y[sel].sum()), "PAC": int((~y[sel]).sum()),
                             "interpretable AUC": auc(a, idx0), "network AUC": auc(b, idx0),
                             "difference": diff, "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    primary = out[(out.subset == "all") & out.weighted]
    verdict = "confirmed" if (primary.hi < 0).all() else "not confirmed"
    out["verdict"] = np.where((out.subset == "all") & out.weighted, verdict, "")
    out.to_csv(write_path("results/afib_reread.csv"), index=False)
    print(out.round(4).to_string(index=False))
    print(f"PRIMARY (weighted, all): {verdict} on cardiologist labels")


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        analyse(sys.argv[2])
        if len(sys.argv) > 3:
            agreement(sys.argv[2], sys.argv[3])
    else:
        {"sample": sample, "export": export}[sys.argv[1]]()
