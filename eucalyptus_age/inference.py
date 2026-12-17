"""
inference.py
------------
Blend inference: average the gamma-boosted probabilities of the v14
(multi-window) and v15 (seasonal) models, argmax, then attach a continuous
age (per-bracket Ridge from the v15 bundle) and the harvest flag.

The window is detected from the column names, so the same bundles run on a
series ending in any month - just pass the 84 months ending at inference time.
"""
import time

import joblib
import numpy as np
import pandas as pd

from .config import AGE_CLIP, AGE_RANGE, LABELS
from .features import align, extract_features, months_from_columns
from .harvest import harvest_flags
from .training import apply_gamma

PRED_COLS = ["predicted_class", "age_range", "continuous_age_years", "continuous_age_months",
             "confidence", "prob_Young", "prob_Mature", "prob_Old", "harvest_detected", "model_version"]


def preprocess(df):
    """Excel '#NAME?' errors -> NaN, cast TS columns to float, interpolate along time."""
    months = months_from_columns(df.columns)
    out = df.copy()
    for idx in ("NDVI", "BSI", "VH", "VV", "RVI"):
        cols = [f"{m}_{idx}" for m in months if f"{m}_{idx}" in out.columns]
        block = out[cols].apply(pd.to_numeric, errors="coerce")  # "#NAME?" etc. -> NaN
        out[cols] = block.interpolate(axis=1, limit_direction="both").to_numpy(copy=True)
    return out


def boosted_proba(bundle, X):
    model = bundle.get("stack", bundle.get("model"))
    return apply_gamma(model.predict_proba(X), bundle["idx_m"], bundle["idx_o"],
                       bundle["gamma_m"], bundle["gamma_o"])


class BlendPredictor:
    """Blend of any number of bundles (production: v14 + v15).

    The continuous-age regressors are taken from `regressor_bundle`
    (default: the last bundle, i.e. v15)."""

    def __init__(self, bundles, regressor_bundle=None, model_version="blend_v14_v15"):
        self.bundles = [joblib.load(b) if isinstance(b, str) else b for b in bundles]
        self.reg_bundle = self.bundles[-1] if regressor_bundle is None else regressor_bundle
        self.classes = list(self.bundles[0].get("classes", self.bundles[0]["le"].classes_))
        for b in self.bundles[1:]:
            assert list(b.get("classes", b["le"].classes_)) == self.classes, "class order differs"
        self.model_version = model_version

    def predict_proba(self, df, months=None):
        months = months or months_from_columns(df.columns)
        probs, feats = [], {}
        for b in self.bundles:
            v = b.get("feature_variant", "v14")
            if v not in feats:
                feats[v] = extract_features(df, months, v)
            probs.append(boosted_proba(b, align(feats[v], b["all_cols"], b["top_feats"])))
        return np.mean(probs, axis=0), feats

    def continuous_age(self, feats, preds, df=None, months=None):
        b = self.reg_bundle
        v = b.get("feature_variant", "v15")
        if v not in feats:
            feats[v] = extract_features(df, months, v)
        X = align(feats[v], b["all_cols"], b["top_feats"]).to_numpy()
        age = np.zeros(len(preds))
        for cls in LABELS:
            mask = preds == cls
            lo, hi = AGE_CLIP[cls]
            if not mask.any():
                continue
            r = b["regressors"].get(cls)
            raw = r["reg"].predict(r["scaler"].transform(X[mask])) if r else np.full(mask.sum(), (lo + hi) / 2)
            age[mask] = np.clip(raw, lo, hi)
        return age

    def run(self, df, verbose=True):
        t0 = time.time()
        months = months_from_columns(df.columns)
        if verbose:
            print(f"  window {months[0]} -> {months[-1]} ({len(months)} months), {len(df):,} farms")
        p, feats = self.predict_proba(df, months)
        preds = np.asarray(self.classes)[p.argmax(1)]
        age = self.continuous_age(feats, preds, df, months)
        out = pd.DataFrame({
            "predicted_class": preds,
            "age_range": [AGE_RANGE[c] for c in preds],
            "continuous_age_years": np.round(age, 3),
            "continuous_age_months": np.round(age * 12, 1),
            "confidence": np.round(p.max(1), 4),
            **{f"prob_{c}": np.round(p[:, self.classes.index(c)], 4) for c in LABELS},
            "harvest_detected": harvest_flags(df, months, preds),
            "model_version": self.model_version,
        }, index=df.index)[PRED_COLS]
        if verbose:
            dist = out["predicted_class"].value_counts(normalize=True).mul(100).round(1).to_dict()
            print(f"  distribution {dist}  harvest {out['harvest_detected'].mean() * 100:.1f}%  "
                  f"[{time.time() - t0:.1f}s]")
        return out
