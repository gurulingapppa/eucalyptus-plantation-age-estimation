import numpy as np

from eucalyptus_age.harvest import compute_harvest_flag, harvest_flags
from eucalyptus_age.synthetic import make_synthetic_farms, month_list


def _row(nd, bs, months):
    r = {}
    for m, a, b in zip(months, nd, bs):
        r[f"{m}_NDVI"], r[f"{m}_BSI"] = a, b
    return r


def test_harvest_needs_both_conditions():
    months = month_list()
    n = len(months)
    nd, bs = np.full(n, 135.0), np.full(n, 100.0)
    nd_cut, bs_cut = nd.copy(), bs.copy()
    nd_cut[-3:], bs_cut[-3:] = 110.0, 115.0
    assert compute_harvest_flag(_row(nd_cut, bs_cut, months), months) == 1
    assert compute_harvest_flag(_row(nd_cut, bs, months), months) == 0   # NDVI only (dry season)
    assert compute_harvest_flag(_row(nd, bs_cut, months), months) == 0   # BSI only
    assert compute_harvest_flag(_row(nd, bs, months), months) == 0


def test_harvest_zeroed_for_non_young():
    months = month_list()
    n = len(months)
    nd, bs = np.full(n, 135.0), np.full(n, 100.0)
    nd[-3:], bs[-3:] = 110.0, 115.0
    import pandas as pd
    df = pd.DataFrame([_row(nd, bs, months)] * 3)
    assert harvest_flags(df, months, ["Young", "Mature", "Old"]).tolist() == [1, 0, 0]


def test_synthetic_schema_and_ranges():
    df = make_synthetic_farms(200, seed=0)
    months = month_list()
    assert len(months) == 84
    nd = df[[f"{m}_NDVI" for m in months]].to_numpy()
    assert 100 <= nd.min() and nd.max() <= 166
    vh = df[[f"{m}_VH" for m in months]].to_numpy()
    assert -25 < vh.mean() < -18
    young = (df["AGE_YEARS"] < 1).mean()
    assert 0.3 < young < 0.6


def test_simulated_fellings_trigger_flag():
    df = make_synthetic_farms(400, seed=5, harvest_rate=0.1)
    months = month_list()
    felled = df[df["HARVEST_SIM"] == 1]
    assert len(felled) > 5
    # fellings only 2 months old dilute the 3-month mean, so recall is high but not perfect
    assert harvest_flags(felled, months).mean() > 0.6
    intact = df[(df["HARVEST_SIM"] == 0) & (df["AGE_YEARS"] > 2.5)]
    assert harvest_flags(intact, months).mean() < 0.1
