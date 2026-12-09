"""Sensitivity analysis after the tests: does the same-data CNN's result depend on its random seed?

Not pre-specified. Every test used one network (afib_cnn.py, seed 0). This
retrains it with seeds 1-5, with the architecture, data, class weights and
25 epochs unchanged; only the seed for weight initialisation, dropout
and shuffling changes. It reports ROC AUC only, which needs no cutoff, so
the 5-fold cutoff step is skipped (each extra cutoff would cost five more
trainings of about 3 hours on a CPU). Scored on the recordings each
main-paper test compared, with the interpretable model's probabilities
from that test:
  test 9  (paper 1): SPH, AF against all other recordings
  test 11 (paper 2): CODE-15% part 0 and the CODE test set, AF against all others
  test 18 (paper 5): MIMIC-IV-ECG, AF against PAC, and on the 159 confirmed AF
(Ningbo has no AF, so it has no AUC.)

    .venv-dnn/bin/python afib_cnn_seeds.py train 1 2 3 4 5   # one network per seed (~3 h each on CPU)
    .venv-dnn/bin/python afib_cnn_seeds.py score              # probabilities for seeds 0-5
    .venv/bin/python afib_cnn_seeds.py report                 # AUCs and differences
Networks go to models/cnn_seeds/ (not committed); probabilities to
results/cnn_seeds_probs_<set>.csv; the report to results/afib_cnn_seeds.csv.
"""

from outputs import write_path      # committed outputs go to rerun/ unless --force
import os
import sys

import numpy as np
import pandas as pd

SEEDS = [1, 2, 3, 4, 5]
SEED_DIR = "models/cnn_seeds"
SETS = ["sph", "code15", "codetest", "mimic18"]


def seed_path(s):
    return f"{SEED_DIR}/cnn_seed{s}.keras"


def train(seeds):
    import tensorflow as tf
    from afib_cnn import dev_data, fit
    threads = int(os.environ.get("CNN_THREADS", "0"))
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    x, meta = dev_data()
    y = (meta.label == "A").values.astype(int)
    os.makedirs(SEED_DIR, exist_ok=True)
    for s in seeds:
        if os.path.exists(seed_path(s)):
            print(f"seed {s}: already trained", flush=True)
            continue
        model = fit(x, y, seed=s, verbose=2)          # one line per epoch
        model.save(seed_path(s) + ".tmp.keras")
        os.replace(seed_path(s) + ".tmp.keras", seed_path(s))
        print(f"seed {s}: saved {seed_path(s)}", flush=True)


def score():
    import tensorflow as tf
    from afib_cnn import MODEL_PATH, preprocess
    from afib_compare_dnn import iter_set
    models = {0: tf.keras.models.load_model(MODEL_PATH)}
    models.update({s: tf.keras.models.load_model(seed_path(s)) for s in SEEDS})
    for name in SETS:
        recs, xs = [], []
        for rec, label, source, sig, fs in iter_set(name):
            recs.append({"record": rec, "label": label})
            xs.append(preprocess(sig, fs))
        x = np.stack(xs)
        out = pd.DataFrame(recs)
        for s, m in models.items():
            out[f"prob_seed{s}"] = m.predict(x, batch_size=256, verbose=0)[:, 0]
        # seed 0 must reproduce the network the tests used
        orig = pd.read_csv(f"results/compare_probs_{name}.csv")
        assert np.allclose(out.prob_seed0.values, orig.prob_cnn.values, atol=1e-4), name
        out.to_csv(write_path(f"results/cnn_seeds_probs_{name}.csv"), index=False)
        print(f"{name}: {len(out)} recordings", flush=True)


def report():
    from sklearn.metrics import roc_auc_score
    from stats import boot_ci

    def tests():
        for name, test in [("sph", "9"), ("code15", "11"), ("codetest", "11")]:
            t = pd.read_csv(f"results/afib_comparison_{name}_recordings.csv", usecols=["record", "label", "patient", "prob_ours"])
            yield f"test {test}: {name}, AF vs all", name, t, False
        t = pd.read_csv("results/afib_afpac_test_recordings.csv").rename(columns={"prob_interp": "prob_ours"})
        yield "test 18: MIMIC, AF vs PAC", "mimic18", t, False
        yield "test 18: MIMIC, confirmed AF vs PAC", "mimic18", t, True

    rows = []
    for what, name, t, confirmed_only in tests():
        probs = pd.read_csv(f"results/cnn_seeds_probs_{name}.csv").drop(columns="label")
        t = t.assign(record=t.record.astype(str)).merge(probs.assign(record=probs.record.astype(str)), on="record")
        if confirmed_only:
            t = t[t.confirmed_af | (t.label != "A")]
        y, g, po = (t.label == "A").values, t.patient.astype(str).values, t.prob_ours.values
        for s in [0] + SEEDS:
            pc = t[f"prob_seed{s}"].values
            lo, hi = boot_ci(lambda i: roc_auc_score(y[i], po[i]) - roc_auc_score(y[i], pc[i]), g)
            rows.append({"comparison": what, "seed": s, "n": len(t), "AF": int(y.sum()),
                         "CNN AUC": roc_auc_score(y, pc), "interpretable AUC": roc_auc_score(y, po),
                         "difference": roc_auc_score(y, po) - roc_auc_score(y, pc), "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(write_path("results/afib_cnn_seeds.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print()
    s = out[out.seed > 0].groupby("comparison", sort=False)
    print(pd.DataFrame({"CNN AUC min": s["CNN AUC"].min(), "CNN AUC max": s["CNN AUC"].max(),
                        "difference min": s.difference.min(), "difference max": s.difference.max(),
                        "upper bound max": s.hi.max()}).round(4).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train([int(a) for a in sys.argv[2:]] or SEEDS)
    elif cmd == "score":
        score()
    elif cmd == "report":
        report()
