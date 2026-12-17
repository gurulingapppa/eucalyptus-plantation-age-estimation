"""End-to-end: multi-window training on synthetic farms -> blend inference."""
import numpy as np
import pandas as pd
import pytest

from eucalyptus_age import BlendPredictor, make_synthetic_farms, month_list, preprocess
from eucalyptus_age.inference import PRED_COLS
from eucalyptus_age.training import (age_to_3cls, apply_gamma, seasonal_windows, shift_farm_older,
                                     train_model, window_rows)


def test_window_label_shift():
    df = make_synthetic_farms(50, seed=0)
    months = month_list()
    w = [x for x in seasonal_windows(months, [2025], (8,)) if x["label"] == "2025-08"][0]
    assert w["months"][-1] == "2025-08" and len(w["months"]) == 80
    out = window_rows(df, w)
    merged = out.merge(df[["UID", "AGE_YEARS"]], on="UID", suffixes=("", "_ref"))
    np.testing.assert_allclose(merged["AGE_YEARS"], merged["AGE_YEARS_ref"] - 4 / 12)
    assert (out["AGE_YEARS"] >= 0.08).all()


def test_shift_farm_older():
    df = make_synthetic_farms(1, seed=0)
    months = month_list()
    r = shift_farm_older(df.iloc[0].to_dict(), months, 12)
    assert r["AGE_YEARS"] == pytest.approx(df.iloc[0]["AGE_YEARS"] + 1)
    assert r[f"{months[0]}_NDVI"] == df.iloc[0][f"{months[12]}_NDVI"]


def test_gamma_boost_renormalises():
    p = np.array([[0.12, 0.40, 0.48]])  # Mature, Old, Young
    q = apply_gamma(p, 0, 1, 3.0, 1.5)
    assert q.sum() == pytest.approx(1.0)
    assert q.argmax() == 1  # borderline Young flips to Old


@pytest.fixture(scope="module")
def bundles():
    tr = make_synthetic_farms(160, seed=1)
    months = month_list()
    b14 = train_model(tr, months, seasonal_windows(months, [2025], (8, 12)), "v14", fast=True, top_k=120)
    b15 = train_model(tr, months, seasonal_windows(months, [2025], (4, 12)), "v15", fast=True, top_k=120)
    return b14, b15


def test_blend_end_to_end(bundles):
    ho = make_synthetic_farms(80, seed=2)
    out = BlendPredictor(list(bundles)).run(ho, verbose=False)
    assert list(out.columns) == PRED_COLS
    assert np.allclose(out[["prob_Young", "prob_Mature", "prob_Old"]].sum(axis=1), 1.0, atol=1e-3)
    acc = (out["predicted_class"].to_numpy() == ho["AGE_YEARS"].apply(age_to_3cls).to_numpy()).mean()
    assert acc > 0.6
    m = out["continuous_age_months"]
    young, mature = out["predicted_class"] == "Young", out["predicted_class"] == "Mature"
    assert m[young].between(1.0, 11.9).all() and m[mature].between(12.0, 23.9).all()
    assert (out.loc[~young, "harvest_detected"] == 0).all()


def test_inference_on_later_window(bundles):
    """Same bundles on a series ending in a different month (dynamic window)."""
    ho = make_synthetic_farms(20, seed=4, end="2027-05")
    out = BlendPredictor(list(bundles)).run(ho, verbose=False)
    assert len(out) == 20 and out["predicted_class"].isin(["Young", "Mature", "Old"]).all()


def test_preprocess_handles_excel_errors():
    df = make_synthetic_farms(3, seed=0).astype(object)
    months = month_list()
    df.loc[0, f"{months[10]}_NDVI"] = "#NAME?"
    df.loc[1, f"{months[0]}_BSI"] = np.nan
    out = preprocess(df)
    vals = out[[f"{m}_NDVI" for m in months]].astype(float)
    assert not vals.isna().any().any()
    assert np.isfinite(out[f"{months[0]}_BSI"].astype(float)).all()
    assert isinstance(out, pd.DataFrame)
