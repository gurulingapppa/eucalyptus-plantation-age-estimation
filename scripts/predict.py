"""
Blend inference CLI.

    python scripts/predict.py input.csv output.csv \
        --bundles models/eucalyptus_v14.pkl models/eucalyptus_v15.pkl

Input: any metadata columns + 84 months of YYYY-MM_NDVI/BSI/VH/VV/RVI ending at
the inference month. Output: the input's non-time-series columns followed by
the 10 prediction columns, in the same row order (positional concat - farm
ids in real deliveries were not guaranteed unique, so no join on id).
"""
import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eucalyptus_age import BlendPredictor, preprocess  # noqa: E402

TS = re.compile(r"^\d{4}-\d{2}_(NDVI|BSI|VH|VV|RVI)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"), ap.add_argument("output")
    ap.add_argument("--bundles", nargs="+", default=["models/eucalyptus_v14.pkl", "models/eucalyptus_v15.pkl"])
    a = ap.parse_args()
    df = preprocess(pd.read_csv(a.input)).reset_index(drop=True)
    res = BlendPredictor(a.bundles).run(df)
    meta = df[[c for c in df.columns if not TS.match(c)]]
    pd.concat([meta, res.reset_index(drop=True)], axis=1).to_csv(a.output, index=False)
    print(f"saved {a.output} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
