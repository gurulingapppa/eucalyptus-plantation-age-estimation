"""
Train the v14 (multi-window) and v15 (seasonal) models, evaluate each and the
blend on a holdout, and save both bundles.

    # end-to-end on synthetic data (CI size, ~1 min)
    python scripts/train_blend.py --synthetic --fast

    # on your own data (same schema: AGE_YEARS + YYYY-MM_<INDEX> columns)
    python scripts/train_blend.py --train train.csv --holdout holdout.csv

Production configuration (private data, 931 train / 311 holdout farms):
  v14: windows ending Aug 2025, Dec 2025 + a simulated May 2026 (+5 months)
  v15: 12 real windows (Apr/Aug/Dec 2022-2025) + simulated +4 / +5 months,
       with season-indicator features
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eucalyptus_age import BlendPredictor, make_synthetic_farms, months_from_columns, preprocess  # noqa: E402
from eucalyptus_age.config import LABELS  # noqa: E402
from eucalyptus_age.training import age_to_3cls, seasonal_windows, train_model  # noqa: E402


def windows_for(variant, months, fast):
    last_year = int(months[-1][:4])
    if variant == "v14":
        return (seasonal_windows(months, [last_year], (8, 12))
                + seasonal_windows(months, [], simulated_shifts=(5,)))
    years = [last_year - 1, last_year] if fast else list(range(last_year - 3, last_year + 1))
    return seasonal_windows(months, years, (4, 8, 12), simulated_shifts=() if fast else (4, 5))


def evaluate(y, pred):
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(), "labels": LABELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"), ap.add_argument("--holdout")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n-train", type=int, default=300), ap.add_argument("--n-holdout", type=int, default=150)
    ap.add_argument("--fast", action="store_true", help="small ensembles / fewer windows (CI)")
    ap.add_argument("--out-dir", default="models")
    a = ap.parse_args()

    if a.synthetic:
        tr, ho = make_synthetic_farms(a.n_train, seed=1), make_synthetic_farms(a.n_holdout, seed=2)
    else:
        tr, ho = preprocess(pd.read_csv(a.train)), preprocess(pd.read_csv(a.holdout))
    months = months_from_columns(tr.columns)
    print(f"train {len(tr)} farms, holdout {len(ho)} farms, window {months[0]} -> {months[-1]}")

    os.makedirs(a.out_dir, exist_ok=True)
    bundles, report = {}, {}
    for v in ("v14", "v15"):
        print(f"\n== {v} ==")
        bundles[v] = train_model(tr, months, windows_for(v, months, a.fast), v, fast=a.fast)
        joblib.dump(bundles[v], os.path.join(a.out_dir, f"eucalyptus_{v}.pkl"))

    y = ho["AGE_YEARS"].apply(age_to_3cls).to_numpy()
    for name, bl in (("v14", [bundles["v14"]]), ("v15", [bundles["v15"]]),
                     ("blend", [bundles["v14"], bundles["v15"]])):
        out = BlendPredictor(bl, regressor_bundle=bundles["v15"], model_version=name).run(ho, verbose=False)
        report[name] = evaluate(y, out["predicted_class"].to_numpy())
        print(f"holdout {name:5s}: acc {report[name]['accuracy']:.3f}  "
              f"balanced {report[name]['balanced_accuracy']:.3f}")
    if "HARVEST_SIM" in ho:
        out = BlendPredictor([bundles["v14"], bundles["v15"]]).run(ho, verbose=False)
        from eucalyptus_age.harvest import harvest_flags
        raw = harvest_flags(ho, months)
        report["harvest_raw_recall_on_simulated_fellings"] = round(float(raw[ho["HARVEST_SIM"] == 1].mean()), 3) \
            if ho["HARVEST_SIM"].sum() else None
        report["harvest_delivered_rate"] = round(float(out["harvest_detected"].mean()), 3)
    with open(os.path.join(a.out_dir, "holdout_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved bundles + holdout_report.json to {a.out_dir}/")
    return report


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
