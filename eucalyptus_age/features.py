"""
features.py
-----------
`make_features(row, months)` turns one farm's 84-month, 5-index time series
into ~755 tail-anchored features. "Tail-anchored" means every feature is
measured backwards from the window END (last 6/12/24... months, lag-year 0
= the most recent 12 months), never from a calendar date. The same model
therefore works for a window ending in May 2026 or July 2028.

Feature groups
  planting scores   per lag-year: low NDVI x high BSI x low VH x later NDVI rise
  multi-horizon     mean/std/min/max/slope/p25/p75/delta over the last
                    6,12,18,24,30,36,48,60,72 months, per index
  lag-year stats    per 12-month segment: min/mean/max/std/amplitude + yoy diffs
  anchors           NDVI rise / BSI drop / VH rise between lag years
  absolute levels   current 3-24 month means, position within own range
  plateau           months above own 75th/90th percentile, longest streak
  cross-index       NDVI/BSI, VH/NDVI ratios, maturity index, correlations
  horizon ratios    short- vs long-window means
  season (v15 only) window-end month as sin/cos + dry/monsoon/post-monsoon
"""
import re

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .config import INDICES, NLAGS

_MONTH_COL = re.compile(r"^(\d{4}-\d{2})_(NDVI|BSI|VH|VV|RVI)$")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def fill_nan(a):
    """Linear interpolation over NaN; all-NaN -> zeros."""
    a = np.array(a, dtype=float)
    nans = np.isnan(a)
    if nans.all():
        return np.zeros_like(a)
    if nans.any():
        idx = np.arange(len(a))
        a[nans] = np.interp(idx[nans], idx[~nans], a[~nans])
    return a


def safe_slope(a):
    a = np.asarray(a, dtype=float)
    if len(a) < 2:
        return 0.0
    try:
        return float(np.polyfit(np.arange(len(a)), a, 1)[0])
    except Exception:
        return 0.0


def smooth_ts(a, window=9, poly=2):
    """Savitzky-Golay smoothing: removes cloud dips without shifting events in time."""
    a = np.asarray(a, dtype=float)
    if len(a) < window:
        return a
    try:
        return savgol_filter(a, window, poly)
    except Exception:
        return a


def lag_seg(a, li, seg=12):
    """12-month segment `li` counted back from the end (li=0 = last 12 months)."""
    n = len(a)
    s, e = max(0, n - (li + 1) * seg), max(0, n - li * seg)
    out = a[s:e]
    return out if len(out) > 0 else np.array([0.0])


def months_from_columns(columns):
    """Sorted YYYY-MM months present in wide-format column names."""
    return sorted({m.group(1) for c in columns if (m := _MONTH_COL.match(str(c)))})


def series(row, months):
    """{index: gap-filled np.array} for one farm."""
    return {idx: fill_nan([row.get(f"{mo}_{idx}", np.nan) for mo in months]) for idx in INDICES}


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def _planting_scores(A, f, nlags):
    nd_s, bs_s, vh_s = smooth_ts(A["NDVI"]), smooth_ts(A["BSI"]), smooth_ts(A["VH"])
    scores = []
    for li in range(nlags):
        sg, sb, sv = lag_seg(nd_s, li), lag_seg(bs_s, li), lag_seg(vh_s, li)
        ndvi_low = float(1.0 - np.mean(sg))
        bsi_high = float(np.mean(sb))
        vh_low = float(max(0, -np.mean(sv) + 0.5))
        rise = float(max(0, np.mean(lag_seg(nd_s, li - 1)) - np.mean(sg))) if li > 0 else 0.05
        sc = ndvi_low * bsi_high * (vh_low + 0.1) * (rise + 0.05)
        scores.append(float(sc))
        f[f"plant_score_lag{li}"] = float(sc)
        f[f"plant_nd_lag{li}"] = float(np.mean(sg))
        f[f"plant_bs_lag{li}"] = float(np.mean(sb))
        f[f"plant_vh_lag{li}"] = float(np.mean(sv))
    best = int(np.argmax(scores))
    f["est_planting_lag"] = float(best)
    f["est_age_from_plant"] = float(best) + 0.5
    tot = sum(scores) + 1e-9
    for li, sc in enumerate(scores):
        f[f"plant_prob_lag{li}"] = sc / tot
    f["planted_in_lag0or1"] = float(best <= 1)
    f["planted_in_lag2"] = float(best == 2)
    f["planted_in_lag3plus"] = float(best >= 3)
    f["plant_recent_vs_old"] = scores[0] / (scores[3] + 1e-9)
    f["plant_lag0_vs_lag2"] = scores[0] / (scores[2] + 1e-9)
    f["plant_lag1_vs_lag3"] = scores[1] / (scores[3] + 1e-9)


def _multi_horizon(A, f):
    for idx in INDICES:
        a = A[idx]
        for hl in (6, 12, 18, 24, 30, 36, 48, 60, 72):
            seg = a[-hl:] if len(a) >= hl else a
            p = f"{idx}_h{hl}"
            f[f"{p}_mean"] = float(np.mean(seg))
            f[f"{p}_std"] = float(np.std(seg))
            f[f"{p}_min"] = float(np.min(seg))
            f[f"{p}_max"] = float(np.max(seg))
            f[f"{p}_slope"] = safe_slope(seg)
            f[f"{p}_p25"] = float(np.percentile(seg, 25))
            f[f"{p}_p75"] = float(np.percentile(seg, 75))
            q = max(3, hl // 4)
            f[f"{p}_delta"] = (float(np.mean(a[-q:])) - float(np.mean(a[-hl:-hl + q]))) if hl <= len(a) else 0.0


def _lag_year_stats(A, f, nlags):
    for idx in INDICES:
        a, means = A[idx], []
        for li in range(nlags):
            seg = lag_seg(a, li)
            v = float(np.mean(seg))
            means.append(v)
            f[f"{idx}_lag{li}_min"] = float(np.min(seg))
            f[f"{idx}_lag{li}_mean"] = v
            f[f"{idx}_lag{li}_max"] = float(np.max(seg))
            f[f"{idx}_lag{li}_std"] = float(np.std(seg))
            f[f"{idx}_lag{li}_amp"] = float(np.max(seg) - np.min(seg))
        for li in range(len(means) - 1):
            f[f"{idx}_lol{li}{li + 1}"] = means[li] - means[li + 1]


def _anchors_and_levels(A, f):
    nd, bs, vh, rv = A["NDVI"], A["BSI"], A["VH"], A["RVI"]
    l0, l1, l2 = (lag_seg(nd, i) for i in range(3))
    b0, b1, b2 = (lag_seg(bs, i) for i in range(3))
    v0, v1, v2 = (lag_seg(vh, i) for i in range(3))
    m = np.mean
    f["anc_ndvi_rise_2yr_now"] = float(m(l0) - m(l2))
    f["anc_ndvi_rise_1yr_now"] = float(m(l0) - m(l1))
    f["anc_ndvi_rise_2yr_1yr"] = float(m(l1) - m(l2))
    f["anc_bsi_drop_2yr_now"] = float(m(b2) - m(b0))
    f["anc_bsi_drop_1yr_now"] = float(m(b1) - m(b0))
    f["anc_vh_rise_2yr_now"] = float(m(v0) - m(v2))
    f["anc_vh_rise_1yr_now"] = float(m(v0) - m(v1))
    f["anc_ndvi_now"], f["anc_ndvi_1yr"], f["anc_ndvi_2yr"] = float(m(l0)), float(m(l1)), float(m(l2))
    f["anc_bsi_now"], f["anc_bsi_1yr"] = float(m(b0)), float(m(b1))
    f["anc_vh_now"], f["anc_vh_1yr"] = float(m(v0)), float(m(v1))
    f["anc_ndvi_early_late"] = float(m(nd[-36:]) - m(nd[:-36])) if len(nd) > 36 else 0.0
    f["anc_bsi_early_late"] = float(m(bs[:-36]) - m(bs[-36:])) if len(bs) > 36 else 0.0
    f["anc_vh_early_late"] = float(m(vh[-36:]) - m(vh[:-36])) if len(vh) > 36 else 0.0

    for w in (3, 6, 12, 18, 24):
        f[f"abs_ndvi_cur{w}m"] = float(m(nd[-w:]))
        f[f"abs_bsi_cur{w}m"] = float(m(bs[-w:]))
        f[f"abs_vh_cur{w}m"] = float(m(vh[-w:]))
        f[f"abs_rvi_cur{w}m"] = float(m(rv[-w:]))
    for name, a in (("ndvi", nd), ("vh", vh), ("bsi", bs)):
        f[f"{name}_pct_of_range"] = (float(m(a[-6:])) - np.min(a)) / (np.max(a) - np.min(a) + 1e-6)
    for w in (6, 12, 24):
        f[f"ndvi_bsi_ratio_{w}m"] = float(m(nd[-w:])) / (float(m(bs[-w:])) + 1e-6)
    f["vh_bsi_ratio_6m"] = float(m(vh[-6:])) / (float(m(bs[-6:])) + 1e-6)


def _plateau(A, f):
    for idx in INDICES:
        a = A[idx]
        p75, p90 = np.percentile(a, 75), np.percentile(a, 90)
        f[f"{idx}_total_above75"] = float(np.sum(a >= p75))
        for w in (12, 24, 36, 48):
            f[f"{idx}_above75_{w}m"] = float(np.sum(a[-w:] >= p75))
            f[f"{idx}_above90_{w}m"] = float(np.sum(a[-w:] >= p90))
        run = best = 0
        for v in a[-48:] >= p75:
            run = run + 1 if v else 0
            best = max(best, run)
        f[f"{idx}_streak75"] = float(best)
        f[f"{idx}_cur6_vs_p75"] = float(np.mean(a[-6:])) - p75
        f[f"{idx}_cur12_vs_p75"] = float(np.mean(a[-12:])) - p75


def _cross_index(A, f):
    nd, bs, vh, vv, rv = (A[i] for i in INDICES)

    def mean(x):
        return float(np.mean(x))

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0

    for hl in (6, 12, 24, 48):
        f[f"cx_nd_bs_h{hl}"] = mean(nd[-hl:]) / (mean(bs[-hl:]) + 1e-6)
        f[f"cx_vh_nd_h{hl}"] = mean(vh[-hl:]) / (mean(nd[-hl:]) + 1e-6)
        f[f"cx_mat_h{hl}"] = (mean(vh[-hl:]) + mean(rv[-hl:])) / (mean(bs[-hl:]) + 1e-6)
    f["cx_ndvi_bsi_corr"] = corr(nd, bs)
    f["cx_vh_nd_corr"] = corr(vh, nd)
    f["cx_vv_vh_corr"] = corr(vv, vh)
    nd75, vh75 = np.percentile(nd, 75), np.percentile(vh, 75)
    f["cx_plateau"] = (float(np.sum(nd[-24:] >= nd75)) + float(np.sum(vh[-24:] >= vh75))) / 48.0

    for idx in ("NDVI", "BSI", "VH"):
        for h1, h2 in ((12, 24), (12, 36), (12, 48), (24, 36), (24, 48), (24, 60), (36, 48), (36, 60), (48, 60)):
            m1, m2 = f.get(f"{idx}_h{h1}_mean", 0.0), f.get(f"{idx}_h{h2}_mean", 0.0)
            f[f"{idx}_r{h1}v{h2}"] = m1 / (m2 + 1e-6)


def shared_features(A, f, nlags=NLAGS):
    """Feature groups used by both model variants (in place on dict `f`)."""
    _planting_scores(A, f, nlags)
    _multi_horizon(A, f)
    _lag_year_stats(A, f, nlags)
    _anchors_and_levels(A, f)
    _plateau(A, f)
    _cross_index(A, f)
    return f


def season_features(months):
    """Where in the year the window ends (v15 only)."""
    end_mo = int(months[-1].split("-")[1])
    return {
        "window_end_month": float(end_mo),
        "window_end_sin": float(np.sin(2 * np.pi * end_mo / 12)),
        "window_end_cos": float(np.cos(2 * np.pi * end_mo / 12)),
        "is_dry_season": float(end_mo in (3, 4, 5)),
        "is_monsoon": float(end_mo in (6, 7, 8, 9)),
        "is_post_monsoon": float(end_mo in (10, 11, 12, 1, 2)),
    }


def make_features_v14(row, months):
    return shared_features(series(row, months), {})


def make_features_v15(row, months):
    return shared_features(series(row, months), season_features(months))


FEATURE_FUNCTIONS = {"v14": make_features_v14, "v15": make_features_v15}


def extract_features(df, months, variant="v14"):
    """DataFrame of farms -> DataFrame of features (one row per farm)."""
    fn = FEATURE_FUNCTIONS[variant]
    rows = df.to_dict(orient="records")
    return pd.DataFrame([fn(r, months) for r in rows]).fillna(0.0)


def align(X, all_cols, top_feats):
    """Match training columns exactly and sanitise values.

    Ratio/slope features can produce inf or values too large for float32 on
    extreme inputs; sklearn casts to float32 internally and raises, so clip."""
    X = X.reindex(columns=all_cols, fill_value=0.0)[list(top_feats)]
    return X.replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-1e15, 1e15)
