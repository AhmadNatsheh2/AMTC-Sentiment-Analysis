#!/usr/bin/env python3
"""Read-only audit of the archived official ASTC evaluation (paper Tables VII–VIII).

This is not the training notebook and does not perform model inference.
Run with the original aggregate ALL_SEEDS_metrics.csv and SUMMARY_mean_std.csv.
Uses only the Python standard library.
"""
import argparse
import csv
import math
import statistics
from pathlib import Path

SEEDS = {42, 123, 2026}
COHORTS = {"official": 11520, "official_clean": 8585}
# Values printed in Table VII; units are percentages (mean, sample SD).
TABLE_VII = {
    "official": {
        "Majority class (0)": (50.07, 0, 33.36, 0, 0, 0),
        "LSTM char": (60.16, 1.46, 60.12, 1.52, 0, 0),
        "LSTM morph": (65.32, 1.10, 65.19, 0.98, 0, 0),
        "MARBERT": (73.53, 0.10, 73.53, 0.10, 100, 0),
        "AMTC-E": (68.43, 1.08, 68.40, 1.05, 19.41, 1.74),
        "AMTC-P": (70.64, 0.61, 70.63, 0.61, 39.86, 2.74),
    },
    "official_clean": {
        "Majority class (0)": (50.86, 0, 33.71, 0, 0, 0),
        "LSTM char": (61.35, 0.70, 61.27, 0.64, 0, 0),
        "LSTM morph": (65.28, 0.39, 64.88, 0.16, 0, 0),
        "MARBERT": (73.59, 0.10, 73.52, 0.12, 100, 0),
        "AMTC-E": (68.77, 0.49, 68.55, 0.40, 19.44, 1.68),
        "AMTC-P": (70.89, 0.22, 70.80, 0.23, 41.51, 2.68),
    },
}
TABLE_VIII = {
    42: (4275, 1493, 2013, 3739),
    123: (3838, 1930, 1824, 3928),
    2026: (4117, 1651, 2000, 3752),
}

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def close(a, b, label, tol=1e-10):
    if not math.isclose(a, b, rel_tol=0, abs_tol=tol):
        raise ValueError(f"{label}: observed {a}, expected {b}")

def rate(r):
    if r["system"] == "MARBERT":
        return 1.0
    if r["system"] in {"LSTM char", "LSTM morph", "Majority class (0)"}:
        return 0.0
    value = float(r["transformer_rate"])
    if not 0 <= value <= 1:
        raise ValueError(f"Invalid Transformer invocation rate: {value}")
    return value

def check(per_seed_path, summary_path):
    per_seed = rows(per_seed_path)
    summary = rows(summary_path)
    keys = [(r["cohort"], r["system"], int(r["seed"])) for r in per_seed]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate cohort/system/seed rows")
    summary_keys = [(r["cohort"], r["system"]) for r in summary]
    if len(summary_keys) != len(set(summary_keys)):
        raise ValueError("Duplicate summary rows")
    summaries = dict(zip(summary_keys, summary))
    number = 0
    for cohort, expected_rows in TABLE_VII.items():
        for system, expected in expected_rows.items():
            series = [r for r in per_seed if r["cohort"] == cohort and r["system"] == system]
            if len(series) != 3 or {int(r["seed"]) for r in series} != SEEDS:
                raise ValueError(f"{cohort}/{system}: incorrect training seeds")
            acc, f1, calls = [], [], []
            for r in series:
                n = int(r["n"])
                tn, fp, fn, tp = (int(r[k]) for k in ("tn", "fp", "fn", "tp"))
                label = f"{cohort}/{system}/seed {r['seed']}"
                if min(tn, fp, fn, tp) < 0 or n != COHORTS[cohort] or tn + fp + fn + tp != n:
                    raise ValueError(f"{label}: invalid confusion matrix or test size")
                a = (tn + tp) / n
                def fscore(correct, errors):
                    return 2 * correct / (2 * correct + errors) if 2 * correct + errors else 0.0
                m = (fscore(tn, fp + fn) + fscore(tp, fp + fn)) / 2
                close(a, float(r["accuracy"]), label + " accuracy")
                close(m, float(r["macro_f1"]), label + " Macro F1")
                acc.append(a)
                f1.append(m)
                calls.append(rate(r))
                number += 2
                if cohort == "official" and system == "AMTC-E":
                    if (tn, fp, fn, tp) != TABLE_VIII[int(r["seed"])]:
                        raise ValueError(f"{label}: Table VIII mismatch")
                    number += 4
            agg = [v for data in (acc, f1, calls)
                   for v in (statistics.mean(data), statistics.stdev(data))]
            s = summaries[(cohort, system)]
            if int(s["seeds"]) != 3 or int(s["n"]) != COHORTS[cohort]:
                raise ValueError(f"{cohort}/{system}: invalid summary cohort")
            for actual, name in zip(agg, ("acc_mean", "acc_std", "f1_mean", "f1_std",
                                         "transformer_rate_mean", "transformer_rate_std")):
                # The source CSV leaves standalone-model call-rate fields blank.
                if s[name] != "":
                    close(actual, float(s[name]), f"{cohort}/{system}/{name}")
                    number += 1
            for actual, target in zip(agg, expected):
                close(round(actual * 100, 2), target, f"{cohort}/{system}/Table VII", 1e-8)
                number += 1
            print(f"{cohort:14} {system:19} Macro F1 {agg[2]*100:5.2f} ± {agg[3]*100:.2f}%"
                  f" | Transformer {agg[4]*100:5.2f} ± {agg[5]*100:.2f}%")
    print(f"PASS — {number} numeric assertions; archived results agree with Tables VII–VIII.")
    print("Scope: aggregate-result consistency only; original training and split provenance are not re-executed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_seed", type=Path, help="Path to ALL_SEEDS_metrics.csv")
    parser.add_argument("summary", type=Path, help="Path to SUMMARY_mean_std.csv")
    args = parser.parse_args()
    check(args.per_seed, args.summary)
