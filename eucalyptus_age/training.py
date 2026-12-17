"""
training.py
-----------
Multi-window training of one 3-class model (v14 or v15 variant).

Why multi-window: a model trained only on windows ending Dec 2025 collapsed
when run on a May 2026 window (Mature predicted for ~300 of 14k farms). Each
labelled farm is therefore replayed at several window ends. For a window that
ends k months before the label reference date, the time series is trimmed to
end there and AGE_YEARS is shifted by -k/12, so the label always describes the
farm *at the window end*. Features are tail-anchored, so the model learns
"what an N-month-old plantation looks like at the end of the series",
regardless of the calendar month.

Pipeline per model
  windows -> per-window rows (+ Mature rows shifted 12/24 months older as
  extra Old samples) -> make_features -> LightGBM importance top-K ->
  SMOTE (train only) -> StackingClassifier(LGBM x2, XGB, ExtraTrees | LogReg)
  -> gamma grid search on an internal test split (balanced accuracy)
  -> per-bracket Ridge regressors for continuous age.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import (AUGMENT_SHIFTS_MONTHS, BRACKET_BOUNDS, GAMMA_M_GRID, GAMMA_O_GRID, INDICES,
                     LABELS, MIN_AGE_AT_WINDOW, SEED, TOP_K_FEATURES)
from .features import extract_features


def age_to_3cls(age):
    if age < 1.0:
        return "Young"
    if age < 2.0:
        return "Mature"
    return "Old"


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------
def _months_between(a, b):
    """b - a in months for 'YYYY-MM' strings."""
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


def seasonal_windows(all_months, years, season_end_months=(4, 8, 12), simulated_shifts=()):
    """Window definitions ending at the given months of the given years.

    The label reference date is the last month of `all_months`. Real windows
    trim the series; simulated windows (end after the reference date) shift
    the series forward by `shift` months and pad with the last-year plateau.
    """
    ref = all_months[-1]
    out = []
    for y in years:
        for m in season_end_months:
            end = f"{y}-{m:02d}"
            if end > ref:
                continue
            k = _months_between(end, ref)
            trimmed = [mo for mo in all_months if mo <= end]
            if len(trimmed) < 36:
                continue
            out.append(dict(label=end, months=trimmed, age_offset=-k / 12.0, shift=0))
    for s in simulated_shifts:
        out.append(dict(label=f"sim+{s}m", months=list(all_months), age_offset=s / 12.0, shift=int(s)))
    return out


def shift_farm_older(row, months, n_months):
    """Move the series n months earlier and pad the tail with the last-year mean:
    the farm now looks n months older at the window end."""
    new = dict(row)
    for idx in INDICES:
        vals = np.array([row.get(f"{m}_{idx}", np.nan) for m in months], float)
        plateau = float(np.nanmean(vals[-12:]))
        shifted = np.concatenate([vals[n_months:], np.full(n_months, plateau)])
        for i, m in enumerate(months):
            new[f"{m}_{idx}"] = float(shifted[i])
    new["AGE_YEARS"] = float(row.get("AGE_YEARS", 0.0)) + n_months / 12.0
    new["label3"] = age_to_3cls(new["AGE_YEARS"])
    return new


def window_rows(df, window):
    recs = df.to_dict(orient="records")
    rows = []
    for rec in recs:
        if window["shift"]:
            rows.append(shift_farm_older(rec, window["months"], window["shift"]))
            continue
        age = float(rec["AGE_YEARS"]) + window["age_offset"]
        if age < MIN_AGE_AT_WINDOW:
            continue  # not planted yet at this window end
        r = dict(rec)
        r["AGE_YEARS"], r["label3"] = age, age_to_3cls(age)
        rows.append(r)
    return pd.DataFrame(rows)


def build_training_matrix(train_df, windows, variant, augment=True, log=print):
    X_parts, y_parts, age_parts = [], [], []
    for w in windows:
        df_w = window_rows(train_df, w)
        if df_w.empty:
            continue
        if augment:
            mature = df_w[df_w["label3"] == "Mature"].to_dict(orient="records")
            aug = [shift_farm_older(r, w["months"], s) for r in mature for s in AUGMENT_SHIFTS_MONTHS]
            if aug:
                df_w = pd.concat([df_w, pd.DataFrame(aug)], ignore_index=True)
        X_parts.append(extract_features(df_w, w["months"], variant))
        y_parts.append(df_w["label3"].to_numpy())
        age_parts.append(df_w["AGE_YEARS"].to_numpy(dtype=float))
        log(f"  window {w['label']:>9}: {len(df_w):5d} rows  "
            f"{dict(zip(*np.unique(y_parts[-1], return_counts=True)))}")
    X = pd.concat(X_parts, ignore_index=True).fillna(0.0)
    return X, np.concatenate(y_parts), np.concatenate(age_parts)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def make_stack(fast=False, seed=SEED):
    import lightgbm as lgb
    import xgboost as xgb

    n = 40 if fast else 600
    base = [
        ("lgb1", lgb.LGBMClassifier(n_estimators=n, num_leaves=63, learning_rate=0.05,
                                    random_state=seed, n_jobs=-1, verbose=-1)),
        ("lgb2", lgb.LGBMClassifier(n_estimators=n, num_leaves=31, learning_rate=0.03, subsample=0.8,
                                    subsample_freq=1, colsample_bytree=0.8, random_state=seed + 1,
                                    n_jobs=-1, verbose=-1)),
        ("xgb", xgb.XGBClassifier(n_estimators=max(30, int(n * 0.83)), max_depth=6, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                                  random_state=seed, n_jobs=-1, verbosity=0)),
        ("et", ExtraTreesClassifier(n_estimators=50 if fast else 400, random_state=seed, n_jobs=-1)),
    ]
    meta = LogisticRegression(max_iter=500, C=1.0)
    return StackingClassifier(estimators=base, final_estimator=meta, cv=3, n_jobs=1)


def select_features(X, y, k=TOP_K_FEATURES, fast=False):
    import lightgbm as lgb

    fs = lgb.LGBMClassifier(n_estimators=60 if fast else 300, num_leaves=63, learning_rate=0.05,
                            random_state=SEED, n_jobs=-1, verbose=-1)
    fs.fit(X, y)
    imp = pd.Series(fs.feature_importances_, index=X.columns)
    return list(imp.nlargest(min(k, X.shape[1])).index)


def apply_gamma(proba, idx_m, idx_o, gamma_m, gamma_o):
    p = np.array(proba, dtype=float, copy=True)
    p[:, idx_m] *= gamma_m
    p[:, idx_o] *= gamma_o
    return p / p.sum(axis=1, keepdims=True)


def tune_gamma(proba, y_true, classes, idx_m, idx_o, gm_grid=GAMMA_M_GRID, go_grid=GAMMA_O_GRID):
    best = (-1.0, 1.0, 1.0)
    for gm in gm_grid:
        for go in go_grid:
            pred = classes[apply_gamma(proba, idx_m, idx_o, gm, go).argmax(1)]
            ba = balanced_accuracy_score(y_true, pred)
            if ba > best[0]:
                best = (ba, gm, go)
    return best


def fit_regressors(X_sel, ages):
    regs = {}
    for name, (lo, hi) in BRACKET_BOUNDS.items():
        mask = (ages >= lo) & (ages < hi + 0.01)
        if mask.sum() < 5:
            regs[name] = None
            continue
        scaler = StandardScaler().fit(X_sel[mask])
        reg = Ridge(alpha=5.0).fit(scaler.transform(X_sel[mask]), ages[mask])
        regs[name] = {"reg": reg, "scaler": scaler}
    return regs


def train_model(train_df, all_months, windows, variant="v14", fast=False, top_k=TOP_K_FEATURES,
                test_size=0.2, log=print):
    """Train one model and return a bundle dict (same layout as production)."""
    t0 = time.time()
    # internal test split on farms, evaluated at the reference window
    lab = train_df["AGE_YEARS"].apply(age_to_3cls)
    tr_idx, te_idx = train_test_split(np.arange(len(train_df)), test_size=test_size,
                                      random_state=SEED, stratify=lab)
    tr_df, te_df = train_df.iloc[tr_idx], train_df.iloc[te_idx]

    X, y, ages = build_training_matrix(tr_df, windows, variant, log=log)
    all_cols = list(X.columns)
    top = select_features(X, y, top_k, fast=fast)
    X_sel = X[top].replace([np.inf, -np.inf], 0.0).clip(-1e15, 1e15)

    from imblearn.over_sampling import SMOTE

    counts = dict(zip(*np.unique(y, return_counts=True)))
    k_nb = max(1, min(5, int(min(counts.values())) - 1))
    X_sm, y_sm = SMOTE(random_state=SEED, k_neighbors=k_nb).fit_resample(X_sel, y)
    log(f"  combined {X.shape}, top {len(top)} feats, SMOTE {counts} -> {len(y_sm)} rows (k={k_nb})")

    stack = make_stack(fast=fast).fit(X_sm, y_sm)
    le = LabelEncoder().fit(LABELS)
    classes = np.asarray(stack.classes_)
    idx_m, idx_o = list(classes).index("Mature"), list(classes).index("Old")

    from .features import align

    X_te = align(extract_features(te_df, all_months, variant), all_cols, top)
    y_te = te_df["AGE_YEARS"].apply(age_to_3cls).to_numpy()
    ba, gm, go = tune_gamma(stack.predict_proba(X_te), y_te, classes, idx_m, idx_o)
    log(f"  gamma_m={gm} gamma_o={go} (test balanced acc {ba:.3f})  [{time.time() - t0:.0f}s]")

    return {
        "model": stack, "le": le, "classes": list(classes), "top_feats": top, "all_cols": all_cols,
        "months": list(all_months), "feature_variant": variant,
        "gamma_m": float(gm), "gamma_o": float(go), "idx_m": idx_m, "idx_o": idx_o,
        "regressors": fit_regressors(X_sel.to_numpy(), ages),
        "bracket_bounds": dict(BRACKET_BOUNDS),
        "test_balanced_accuracy": float(ba),
    }
