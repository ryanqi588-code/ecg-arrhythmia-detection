"""When each test's data arrived on the author's computer, from local file creation times.

The pre-specification commits fix each test's plan; GitHub's push log
(check_registrations.py) shows when each was public. Neither shows when the
test data were downloaded or opened. This records the one local trace there
is: the creation time (macOS st_birthtime) of the downloaded files under
data/, for label or header files (which some tests chose recordings from)
and for signal files, next to the time GitHub first received each test's
pre-specification commit (results/registration_check.csv, from
check_registrations.py). Tests 3-7 were committed 14-140 minutes before they
were pushed; the push is the public record, so times are measured from it.

Weak evidence: file times are local, can be changed, and say nothing about
whether a file was opened. Unpacked archives keep their members' original
dates, so for zips and tars the unpacking time is the folder's or file's
status-change time (st_ctime), shown separately. Holter data (tests 1-2) were
streamed and only cached, so they have no download times.

    python data_arrival_times.py     # needs the data/ folder this project was run with
Writes results/data_arrival_times.csv.
"""

import datetime as dt
import os
import subprocess

import pandas as pd

from outputs import write_path

SIGNAL = (".mat", ".dat", ".h5", ".hdf5", ".zip", ".tar.gz")
LABEL = (".hea", ".csv")

# (test, paper test, pre-specification commit, [(what, path, kind)]); kind: "label", "signal" or "unpacked"
TESTS = [
    ("3", "", "d52e2f5", [("Challenge 2017", "data/cinc2017", "signal")]),
    ("4", "", "5f92136", [("CPSC 2018", "data/cpsc2018", "signal")]),
    ("5", "", "23da508", [("CPSC-extra", "data/cpsc2018_extra", "signal")]),
    ("6", "", "e1b24b9", [("Georgia", "data/georgia", "signal")]),
    ("7", "", "dba1e05", [("PTB-XL labels", "data/ptbxl/ptbxl_database.csv", "label"),
                          ("PTB-XL", "data/ptbxl", "signal")]),
    ("8", "", "fa9efa8", [("Chapman headers", "data/chapman", "label"), ("Chapman", "data/chapman", "signal")]),
    ("9", "1", "759d00c", [("SPH labels", "data/sph/metadata.csv", "label"),
                           ("SPH archive", "data/sph/records.tar.gz", "signal"),
                           ("SPH unpacked", "data/sph/records", "unpacked")]),
    ("10", "", "85c65d2", [("SPH unpacked", "data/sph/records", "unpacked")]),
    ("11", "2", "d8c5ce2", [("Ningbo", "data/ningbo", "signal"),
                            ("CODE-15% labels", "data/code15/exams.csv", "label"),
                            ("CODE-15% part 0", "data/code15/exams_part0.zip", "signal"),
                            ("CODE-15% part 0 unpacked", "data/code15/exams_part0.hdf5", "unpacked"),
                            ("CODE test set", "data/ribeiro/data.zip", "signal"),
                            ("CODE test set unpacked", "data/ribeiro/data", "unpacked")]),
    ("12", "3", "6da6e6b", [("CODE-15% part 1", "data/code15/exams_part1.zip", "signal"),
                            ("CODE-15% part 1 unpacked", "data/code15/exams_part1.hdf5", "unpacked")]),
    ("13", "", "007f6ab", [("INCART headers", "data/incart", "label"), ("INCART", "data/incart", "signal"),
                           ("CODE-15% part 2", "data/code15/exams_part2.zip", "signal"),
                           ("CODE-15% part 2 unpacked", "data/code15/exams_part2.hdf5", "unpacked")]),
    ("14", "", "9d82cbf", [("MIMIC reports", "data/mimic/machine_measurements.csv", "label"),
                           ("MIMIC", "results/mimic_selected.txt", "list")]),
    ("15", "", "041a560", [("MIMIC", "results/mimic15_selected.txt", "list")]),
    ("16", "", "ba3839e", [("MIMIC", "results/mimic16_selected.txt", "list")]),
    ("17", "4", "8884656", [("CODE-15% part 3", "data/code15/exams_part3.zip", "signal"),
                            ("CODE-15% part 3 unpacked", "data/code15/exams_part3.hdf5", "unpacked")]),
    ("18", "5", "9d6edc8", [("MIMIC", "results/mimic18_selected.txt", "list")]),
]


def pushed():
    """GitHub's first-push time of each pre-specification commit, as check_registrations.py recorded it."""
    reg = pd.read_csv("results/registration_check.csv", dtype=str)
    col = next(c for c in reg.columns if c.startswith("registration pushed"))
    return {r["registration"]: dt.datetime.fromisoformat(r[col].replace("Z", "+00:00")) for _, r in reg.iterrows()}


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


def times(path, kind):
    """First and last creation time of the matching files (status-change time for 'unpacked')."""
    if kind == "list":                           # the MIMIC signals named in a committed recording list
        paths = [f"data/mimic/{line.split()[0]}.hea" for line in open(path) if line.strip()]
        paths = [p for p in paths if os.path.exists(p)]
        ts = [os.stat(p).st_birthtime for p in paths]
    elif kind == "unpacked":
        ts = [os.stat(path).st_ctime]
    elif os.path.isfile(path):
        ts = [os.stat(path).st_birthtime]
    else:
        ext = LABEL if kind == "label" else SIGNAL
        ts = [os.stat(os.path.join(d, f)).st_birthtime for d, _, fs in os.walk(path) for f in fs if f.endswith(ext)]
        ts = [t for t in ts if utc(t).year >= 2026]   # archive members keep their original dates
    return (utc(min(ts)), utc(max(ts)), len(ts)) if ts else (None, None, 0)


if __name__ == "__main__":
    rows, push = [], pushed()
    for test, paper, commit, items in TESTS:
        c = subprocess.run(["git", "show", "-s", "--format=%cI", commit], capture_output=True, text=True,
                           check=True).stdout.strip()
        committed = dt.datetime.fromisoformat(c).astimezone(dt.timezone.utc)
        ct = push[commit]
        for what, path, kind in items:
            first, last, n = times(path, kind)
            rows.append({"test": test, "paper test": paper, "pre-specification commit": commit,
                         "committed (UTC)": committed.isoformat(timespec="seconds"),
                         "pushed (UTC)": ct.isoformat(timespec="seconds"), "data": what, "kind": kind,
                         "files": n, "first (UTC)": first.isoformat(timespec="seconds") if first else "",
                         "last (UTC)": last.isoformat(timespec="seconds") if last else "",
                         "first relative to push (min)": round((first - ct).total_seconds() / 60, 1) if first else "",
                         "last relative to push (min)": round((last - ct).total_seconds() / 60, 1) if last else ""})
    out = pd.DataFrame(rows)
    out.to_csv(write_path("results/data_arrival_times.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out[["test", "paper test", "pushed (UTC)", "data", "kind", "files", "first relative to push (min)",
               "last relative to push (min)"]].to_string(index=False))
