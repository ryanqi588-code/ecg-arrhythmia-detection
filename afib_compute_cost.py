"""Computational cost of the three models on the same recordings (a measurement, not a test).

For the first 200 recordings of test 18's MIMIC-IV-ECG set (results/mimic18_selected.txt,
in file order), times the work from a loaded 10 s 12-lead signal to an AF probability,
one recording at a time on one CPU thread (reading the file is not timed):

  logistic - af.clinical_features (beats on I, II and V1; features on all 12 leads)
             plus predict.score_features (11 inputs, a weighted sum, a sigmoid)
  cnn      - afib_cnn.preprocess plus one forward pass of the same-data CNN
  ribeiro  - afib_compare_dnn.to_ribeiro plus one forward pass of Ribeiro et al.'s network

Each model also gets its number of fitted parameters and the size of its model file.
Two parts, because the networks need the TensorFlow environment:

  .venv/bin/python afib_compute_cost.py ours [--force]
  .venv-dnn/bin/python afib_compute_cost.py nets [--force]

Both update results/compute_cost.csv (one row per model). Times depend on the machine;
the CSV records which one.
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from afib_mimic_select import MIMIC_DIR, load_mimic, read_selected
from outputs import write_path

OUT = "results/compute_cost.csv"
N = 200
WARMUP = 5


def recordings():
    for path, _, _ in read_selected("mimic18_selected")[:N]:
        sig, fs = load_mimic(f"{MIMIC_DIR}/{path}")
        yield sig[: int(round(10 * fs))], fs


def machine():
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = ""
    return f"{cpu or platform.processor()}, {platform.system()}, 1 thread"


def timed(fn, signals):
    for sig, fs in signals[:WARMUP]:
        fn(sig, fs)
    ms = []
    for sig, fs in signals:
        t = time.perf_counter()
        fn(sig, fs)
        ms.append(1000 * (time.perf_counter() - t))
    return np.array(ms)


def row(model, ms, params, path):
    return {"model": model, "recordings": len(ms),
            "median_ms": round(float(np.median(ms)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "parameters": int(params),
            "file_kb": round(os.path.getsize(path) / 1024, 1),
            "machine": machine()}


def save(rows):
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.model.isin(new.model)]
    order = {"logistic": 0, "cnn": 1, "ribeiro": 2}
    out = pd.concat([old, new]).sort_values("model", key=lambda s: s.map(order))
    out.to_csv(write_path(OUT), index=False)
    print(out.to_string(index=False))


def ours(signals):
    from af import clinical_features
    from predict import MODEL, load_model, score_features
    model = load_model()

    def run(sig, fs):
        r = clinical_features(sig[:, [0, 1, 6]], fs, False, "multilead", sig)
        return None if r is None else score_features(r, model)

    n_params = (pd.read_csv(MODEL).feature != "cutoff").sum()     # 11 weights and the intercept
    return [row("logistic", timed(run, signals), n_params, MODEL)]


def nets(signals):
    import tensorflow as tf
    import tf_keras
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from afib_cnn import MODEL_PATH, preprocess
    from afib_compare_dnn import RIBEIRO_MODEL, to_ribeiro
    cnn = tf.keras.models.load_model(MODEL_PATH)
    rib = tf_keras.models.load_model(RIBEIRO_MODEL, compile=False)
    run_c = lambda sig, fs: cnn(preprocess(sig, fs)[None], training=False).numpy()
    run_r = lambda sig, fs: rib(to_ribeiro(sig, fs)[None], training=False).numpy()
    return [row("cnn", timed(run_c, signals), cnn.count_params(), MODEL_PATH),
            row("ribeiro", timed(run_r, signals), rib.count_params(), RIBEIRO_MODEL)]


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part not in ("ours", "nets"):
        sys.exit(__doc__)
    signals = list(recordings())
    save(ours(signals) if part == "ours" else nets(signals))
