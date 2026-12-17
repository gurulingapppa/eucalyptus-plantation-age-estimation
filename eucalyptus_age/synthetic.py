"""
synthetic.py
------------
Synthetic farms in the exact schema of the private training data, so the
whole pipeline (features -> multi-window training -> blend -> harvest) runs
end to end in CI and on a laptop.

The real data cannot be published (farm locations and ground-truth ages
belong to the client). The generator reproduces its *aggregate* behaviour:

  * stored scale (index + 1) * 100 for NDVI/BSI; NDVI p1-p99 ~ 101-157,
    BSI ~ 78-132; VH ~ -22.7 to -18.6 dB; VV ~ -19.2 to -15.4 dB; RVI ~ 1.0-1.55
  * a previous rotation (high NDVI / low BSI), a clear-fell + bare-soil dip at
    planting, then a logistic canopy recovery over ~2 years
  * a monsoon-driven seasonal cycle and month-to-month noise
  * age mix close to the training set: ~44 % Young, ~31 % Mature, ~25 % Old

Numbers produced from synthetic data say nothing about the real model;
the real results are in results/.
"""
import numpy as np
import pandas as pd

from .config import INDICES, N_MONTHS


def month_list(end="2025-12", n=N_MONTHS):
    end_p = pd.Period(end, freq="M")
    return [str(end_p - (n - 1 - i)) for i in range(n)]


def _age_to_bracket5(age):
    for lo, name in ((4, "4+"), (3, "3 to 4"), (2, "2 to 3"), (1, "1 to 2")):
        if age >= lo:
            return name
    return "0 to 1"


def _farm_series(rng, months, age_years, harvested_recently):
    n = len(months)
    t = np.arange(n, dtype=float)
    plant_idx = n - 1 - age_years * 12.0          # month index of planting (can be fractional)
    mo = np.array([int(m[5:7]) for m in months])
    season = np.cos(2 * np.pi * (mo - 9) / 12.0)  # peak greenness ~September (post-monsoon)

    # canopy fraction: previous rotation = 1, cleared at planting, logistic regrowth
    since = t - plant_idx
    regrowth = 1.0 / (1.0 + np.exp(-(since - rng.uniform(6, 20)) / rng.uniform(3.0, 6.0)))
    regrowth *= rng.uniform(0.6, 1.0)  # site quality / stocking: some coupes never close canopy
    canopy = np.where(since < -2, 1.0, np.where(since < 0, 0.05, regrowth))
    if harvested_recently:
        canopy[-rng.integers(2, 4):] = 0.02

    vigour = rng.normal(0, 1)
    ndvi = 108 + 26 * canopy + (4 + 4 * canopy) * season + 1.5 * vigour + rng.normal(0, 3.5, n)
    bsi = 118 - 20 * canopy - 3 * season - vigour + rng.normal(0, 3.0, n)
    vh = -21.3 + 1.6 * canopy + 0.25 * season + rng.normal(0, 0.35, n)
    vv = -17.8 + 1.0 * canopy + 0.2 * season + rng.normal(0, 0.35, n)
    rvi = 1.18 + 0.22 * canopy + 0.03 * season + rng.normal(0, 0.03, n)
    return {"NDVI": np.clip(ndvi, 100, 166), "BSI": bsi, "VH": vh, "VV": vv, "RVI": rvi}


def make_synthetic_farms(n_farms=300, end="2025-12", seed=0, harvest_rate=0.03, n_months=N_MONTHS,
                         label_noise=0.2):
    """Wide DataFrame: UID, AGE_YEARS, AGE_BRACKET + YYYY-MM_<INDEX> columns."""
    rng = np.random.default_rng(seed)
    months = month_list(end, n_months)
    groups = rng.choice(3, size=n_farms, p=[0.44, 0.31, 0.25])
    ages = np.where(groups == 0, rng.uniform(0.05, 1.0, n_farms),
                    np.where(groups == 1, rng.uniform(1.0, 2.0, n_farms),
                             2.0 + rng.gamma(1.5, 0.6, n_farms)))
    ages = np.clip(ages, 0.05, 5.5)

    records = []
    for i, age in enumerate(ages):
        harvested = bool(age > 2.0 and rng.random() < harvest_rate * 4)  # mature coupe felled in the last months
        s = _farm_series(rng, months, age, harvested)
        # recorded age carries survey uncertainty (planting date known to ~a season)
        rec_age = float(np.clip(age + rng.normal(0, label_noise), 0.02, None))
        rec = {"UID": f"SYN{i:05d}", "AGE_YEARS": round(rec_age, 3),
               "AGE_BRACKET": _age_to_bracket5(rec_age), "HARVEST_SIM": int(harvested)}
        for idx in INDICES:
            for m, v in zip(months, s[idx]):
                rec[f"{m}_{idx}"] = round(float(v), 4)
        records.append(rec)
    return pd.DataFrame(records)
