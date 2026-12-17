import numpy as np
import pandas as pd

from eucalyptus_age.features import (align, extract_features, fill_nan, lag_seg, make_features_v14,
                                     make_features_v15, months_from_columns)
from eucalyptus_age.synthetic import make_synthetic_farms, month_list


def test_fill_nan_interpolates_and_handles_all_nan():
    np.testing.assert_allclose(fill_nan([1, np.nan, 3]), [1, 2, 3])
    np.testing.assert_allclose(fill_nan([np.nan, np.nan]), [0, 0])


def test_lag_seg_is_tail_anchored():
    a = np.arange(36)
    assert lag_seg(a, 0).tolist() == list(range(24, 36))
    assert lag_seg(a, 2).tolist() == list(range(0, 12))
    assert lag_seg(a, 5).tolist() == [0.0]


def test_months_from_columns():
    cols = ["UID", "2025-01_NDVI", "2025-02_BSI", "2025-01_VH", "AGE_YEARS"]
    assert months_from_columns(cols) == ["2025-01", "2025-02"]


def test_feature_counts_and_season_flags():
    df = make_synthetic_farms(3, seed=0)
    months = month_list()
    f14 = make_features_v14(df.iloc[0].to_dict(), months)
    f15 = make_features_v15(df.iloc[0].to_dict(), months)
    assert len(f14) == 755
    assert len(f15) == 761
    assert set(f15) - set(f14) == {"window_end_month", "window_end_sin", "window_end_cos",
                                   "is_dry_season", "is_monsoon", "is_post_monsoon"}
    assert f15["is_post_monsoon"] == 1.0  # window ends December


def test_features_are_shift_invariant_in_calendar():
    """Same values, different calendar months -> identical v14 features (tail-anchored)."""
    df = make_synthetic_farms(1, seed=3)
    m1 = month_list("2025-12")
    m2 = month_list("2027-05")
    row2 = {f"{b}_{c.split('_')[1]}": df.iloc[0][c] for c in df.columns if "_" in c and c[:4].isdigit()
            for a, b in zip(m1, m2) if c.startswith(a)}
    assert make_features_v14(df.iloc[0].to_dict(), m1) == make_features_v14(row2, m2)


def test_align_sanitises_inf_and_missing_columns():
    X = pd.DataFrame({"a": [np.inf, 1.0], "b": [np.nan, 1e30]})
    out = align(X, ["a", "b", "c"], ["c", "b", "a"])
    assert list(out.columns) == ["c", "b", "a"]
    assert np.isfinite(out.to_numpy()).all()
    assert out["b"].max() <= 1e15


def test_extract_features_shape():
    df = make_synthetic_farms(5, seed=1)
    X = extract_features(df, month_list(), "v15")
    assert X.shape == (5, 761)
    assert not X.isna().any().any()
