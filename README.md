# Eucalyptus Plantation Age Estimation & Harvest Detection

[![CI](https://github.com/gurulingapppa/eucalyptus-plantation-age-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/gurulingapppa/eucalyptus-plantation-age-estimation/actions/workflows/ci.yml)

This model estimates the age of smallholder eucalyptus pulpwood plantations: **Young (0–1 yr), Mature (1–2 yr) or Old (2+ yr)**. It also gives a continuous age in months and flags **recent clear-fell harvests**. The only inputs are 7 years of monthly Sentinel-2 (NDVI, BSI) and Sentinel-1 (VH, VV, RVI) time series per farm.

I built it for a pulpwood/paper company client and ran it in production on **≈89,000 farms** across three regions.

| | |
|---|---|
| **Production model** | Blend of two multi-window stacking ensembles (v14 + v15) |
| **Holdout accuracy (311 farms)** | **73.3 %** (balanced 73.2 %). Per-class recall: Young 74.5 % · Mature 70.5 % · Old 74.7 % |
| **Binary 0–2 yr vs 2+ yr** | 82.3 % |
| **Continuous-age error (Ridge, validation)** | Young 1.4 mo · Mature 2.9 mo · Old 3.8 mo MAE |
| **Speed** | ~2 min per 14k farms on a laptop CPU (Apple M3 Pro), ~60 min per 100k |
| **Robustness** | Holdout re-run on re-processed radar data: 72.7 % (−0.6 pt), no retraining |

> **Data & weights are private.** The farm polygons, ground-truth ages and trained bundles belong to the client and are not in this repo. Everything here (code, results, figures) is either the real pipeline or *aggregate* metrics from it. A **synthetic data generator** with the same schema lets the full pipeline train and run end to end in CI.

---

## Problem

Pulpwood companies buy eucalyptus from thousands of small farms on a 3–5-year coppice rotation. Procurement planning needs to know **how old every plot is**, which decides when it can be harvested, and **which plots were just felled**. Field surveys cover only a few hundred plots a year. The goal was to label every plot from satellite data alone, refreshed at any month of the year.

What makes it hard:
- **Within-class variety.** A 2-month-old and a 10-month-old plot are both "Young" but look nothing alike.
- **Ambiguous transitions.** Dry-season NDVI dips look like clearing events.
- **Little labelled data.** 931 labelled training farms. Only 64 are older than 3 years and 12 older than 4.
- **Moving time window.** The model has to work for a window ending in **any** month, not just the survey month.

## Data schema

One row per farm, wide format, **84 monthly columns per index**, ending at the inference month:

| Column | Meaning | Typical range |
|---|---|---|
| `YYYY-MM_NDVI` | Sentinel-2 NDVI, monthly composite, stored as `(NDVI + 1) × 100` | 101 – 157 |
| `YYYY-MM_BSI` | Bare-soil index `((SWIR1+R)−(NIR+B))/((SWIR1+R)+(NIR+B))`, same scaling | 78 – 132 |
| `YYYY-MM_VH`, `YYYY-MM_VV` | Sentinel-1 backscatter (dB) | −22.7 – −18.6 / −19.2 – −15.4 |
| `YYYY-MM_RVI` | Radar vegetation index | 1.0 – 1.55 |
| `AGE_YEARS` *(training only)* | Years since planting at the label reference date | 0.01 – 8.5 |

The training labels are 931 train / 311 holdout farms with surveyed planting dates. 3-class split: Young 411 · Mature 284 · Old 236. Label-derived columns (`AGE_*`, survey dates, harvest dates) are **never** model inputs. At inference only the `YYYY-MM_<INDEX>` columns are read.

## Pipeline

```mermaid
flowchart LR
    A["84-month S1/S2 series<br/>NDVI · BSI · VH · VV · RVI"] --> B["preprocess<br/>#NAME? → NaN, interpolate"]
    B --> C1["make_features_v14<br/>755 tail-anchored features"]
    B --> C2["make_features_v15<br/>+ 6 season features = 761"]
    C1 --> D1["v14 stack<br/>LGBM×2 · XGB · ET → LogReg"]
    C2 --> D2["v15 stack<br/>LGBM×2 · XGB · ET → LogReg"]
    D1 --> E1["gamma boost<br/>×γm Mature, ×γo Old"]
    D2 --> E2["gamma boost"]
    E1 --> F["mean probability<br/>→ argmax"]
    E2 --> F
    F --> G["class + confidence"]
    C2 --> H["per-bracket Ridge<br/>continuous age (clipped)"]
    G --> H
    B --> I["harvest rule<br/>NDVI crash ∧ BSI spike"]
    G --> I
    H --> J["output: class · age · probs · harvest"]
    I --> J
```

### Training: multi-window with label shifting

The first good model, v3 (71.4 % holdout), was trained on windows ending **December 2025**. On a window ending **May 2026** it fell apart: Mature was predicted for only ~300 of 14k farms. The fix was to make the model independent of the window end:

1. **Replay every labelled farm at several window ends.** For a window ending *k* months before the label date, the series is trimmed and `AGE_YEARS −= k/12`. The label then always describes the farm *at the window end*.
   - **v14:** Aug 2025, Dec 2025, plus a *simulated* May 2026. The simulated window shifts the series 5 months forward and pads it with the last-year plateau.
   - **v15:** 12 real windows (Apr/Aug/Dec 2022–2025) plus 2 simulated 2026 windows, and season-indicator features. Windows from 2019–2021 were dropped because they hold only 2–11 labelled farms each, which is noise.
2. **Tail-anchored features.** Every feature is measured back from the last month: last 6/12/…/72 months, lag-year 0 = most recent 12 months. "18 months old" looks the same in any calendar month.
3. **Old-class augmentation.** Each Mature row is also shifted 12 and 24 months older and added as an extra Old sample.
4. **Feature selection.** LightGBM importance keeps the top 250 of ~755 features.
5. **SMOTE** on the training split only. `k_neighbors = min(5, smallest_class − 1)`.
6. **Stacking ensemble.** 2 × LightGBM (63/31 leaves), XGBoost (depth 6) and ExtraTrees (400 trees), with a logistic-regression meta-learner on 3-fold out-of-fold probabilities.
7. **Gamma boost.** The stack under-calls the minority classes, so P(Mature) and P(Old) are multiplied by γm and γo and renormalised. The values are grid-searched for *balanced* accuracy on the internal test split. The holdout is never touched.
8. **Continuous age.** One `StandardScaler → Ridge(α=5)` per bracket. The prediction is clipped so that `round(age × 12, 1)` never lands exactly on 12.0 or 24.0 months, which would put a farm in the wrong band.

### Features (`eucalyptus_age/features.py`)

| Group | Examples | Why |
|---|---|---|
| Planting score per lag-year | SG-smoothed `(1−NDVI) × BSI × low-VH × next-year NDVI rise` | Finds the clear-fell → replant year |
| Multi-horizon stats | mean/std/min/max/slope/p25/p75/delta over 6…72 months × 5 indices | Canopy closure trajectory |
| Lag-year stats | per-year min/mean/max/std/amplitude + year-on-year differences | Seasonal amplitude shrinks as canopy closes |
| Anchors & absolute levels | NDVI rise / BSI drop between lag years; current level within the farm's own range | Scale-free age cues |
| Plateau | months above own p75/p90, longest p75 streak | Old plots sit on a plateau |
| Cross-index | NDVI/BSI, VH/NDVI, (VH+RVI)/BSI, correlations | Optical vs radar agreement |
| Season (v15) | window-end month sin/cos, dry/monsoon/post-monsoon | Lets one model serve any month |

## Results

![Holdout confusion matrices](docs/images/confusion_matrices.png)

| Model | Holdout acc | Balanced | Young R | Mature R | Old R |
|---|---|---|---|---|---|
| v14 multi-window | 71.7 % | 71.7 % | 72 % | 69 % | 73 % |
| v15 seasonal | 68.2 % | 66.8 % | 76 % | 61 % | 63 % |
| **Blend v14 + v15** | **73.3 %** | **73.2 %** | **74.5 %** | **70.5 %** | **74.7 %** |

The two models make *different* mistakes. v15 is better on Young, while v14 is better on Mature and Old. Averaging their probabilities gains +1.6 pt over the best single model. Production simulation (time-series columns only, no labels) gave the same numbers as the holdout, so there is no label leakage.

Full numbers: [`results/metrics.json`](results/metrics.json) · [`results/holdout_confusion_matrices.json`](results/holdout_confusion_matrices.json) · [`results/model_evolution.md`](results/model_evolution.md)

### Gamma trade-off in delivery

![Gamma trade-off](docs/images/gamma_tradeoff.png)

In the first bulk runs, the tuned model (γm 3.5 / 2.0) predicted only 17 % Mature in region A, against 30.5 % in the labelled data. This looked like systematic under-calling. γm was raised to **5.0** in both bundles for delivery. This lowers holdout accuracy to **69.1 %** (balanced 68.4 %), which I report openly as a deliberate business trade-off rather than hide behind the 73.3 %.

![Regional Mature share](docs/images/regional_mature_share.png)

## What didn't work (and the numbers that said so)

![Model evolution](docs/images/model_evolution.png)

| Attempt | Result | Lesson |
|---|---|---|
| **Fusion model** (regression + stacking, Young = 0–2 yr) | 78.8 % holdout, but Mature recall **34.5 %** and Old **14.3 %** | Accuracy paradox: 75 % of farms were "Young", so headline accuracy hid a useless model. Since then I report balanced accuracy and per-class recall. |
| **Hard cascade** (0–2 yr gate → young/old sub-models) | Gate 83.3 %, 4-class 67.8 % | Gate errors propagate. Even with *perfect* sub-models the ceiling is **79.1 %**. Flat multi-class is better. |
| **Sub-annual bins** `[0, 0.7, 1.4, 2.5]` yr | ~58 % | Monthly composites can't separate an 8- from a 10-month plot. Use 1-year bins. |
| **Episode / backward-scan planting detection** (v13–v16) | 63–65 % (5 brackets) | Dry-season NDVI dips pass the "clearing" test before the scan reaches the real one. |
| **All 23 seasonal windows from 2019** | 67.8 % | Early windows have 2–11 labelled farms each. More windows ≠ more signal. |
| **Single fixed-window model** (v3, Dec 2025) | 71.4 % at Dec, Mature collapse at May | Led to the multi-window design. |
| **5 / 4 brackets** | 64 % / 68 % | Too few 3+ yr labels (64 farms). 3 classes is the honest granularity for this data. |

A separate **binary model** (0–2 yr vs 2+ yr, NDVI growth-start auto-detection) reaches **82.3 %**. Lowering its decision threshold to ~0.35 balances per-class recall from 89 % / 63 % to 81 % / 78 %.

## Harvest detection

![Harvest logic](docs/images/harvest_logic.png)

A farm is flagged when **both** of these hold in the last 3 months (stored scale):
- **NDVI crash:** mean NDVI is more than 8 units below the previous 15 months (trees removed).
- **BSI spike:** mean BSI is more than 2 units above the series median (soil exposed).

Requiring both rejects dry-season greenness loss (NDVI only) and ploughing of neighbouring fields (BSI only). For visual review, 50 of the strongest-drop farms were rendered with their recent NDVI/BSI next to seven 15-day Sentinel-2 false-colour composites (NIR/Red/Green). Healthy canopy is red; felled ground is dark brown. It fired on **17.3 %** of region A farms, which is plausible for a 3–5-year rotation.

The flag is **delivered only for farms predicted Young**. A felled plot restarts its age clock, so `harvest=1` next to a Mature/Old age would contradict itself.

## Scale

| Run | Farms | Notes |
|---|---|---|
| Region A | 13,690 | ~2 min end to end on a laptop |
| Region B | 21,675 | Input had Excel `#NAME?` errors → NaN → time-axis interpolation |
| Region C | 51,559 | Assembled from batch files and de-duplicated |
| Additional batch | 2,295 | |
| **Total** | **≈89,000** | Positional concat of metadata + predictions (farm ids were not guaranteed unique) |

## Limitations

- **Small labelled set.** 931 farms; the 3+ yr classes are thin. Per-class holdout counts are 137 / 95 / 79, so ±3–5 pt confidence intervals.
- **Labels are survey planting dates** with seasonal uncertainty. Bracket boundaries (12 / 24 months) are inherently fuzzy.
- **Regional transfer is not validated.** All labels come from one region. Other regions' class mixes are *predicted*, not checked.
- **Harvest is rule-based** and has no labelled precision/recall. Visual FCC checks only.
- **Synthetic data** in this repo exercises the code. Its accuracy says nothing about real-world performance.
- **Index scaling.** Reused bundles need inputs on the same scale (stored NDVI/BSI, dB radar). `extraction.py` is a public re-implementation, not the production extractor.

## Quick start

```bash
pip install -r requirements.txt          # or: pip install -e ".[dev]"

# 1. end-to-end on synthetic farms (~1 min): trains v14 + v15, evaluates the blend
python scripts/train_blend.py --synthetic --fast

# 2. predict any 84-month window (window auto-detected from column names)
python scripts/predict.py farms.csv predictions.csv \
    --bundles models/eucalyptus_v14.pkl models/eucalyptus_v15.pkl

# 3. regenerate figures from results/
python scripts/make_figures.py

pytest -q
```

```python
from eucalyptus_age import BlendPredictor, preprocess
import pandas as pd

farms = preprocess(pd.read_csv("farms.csv"))
out = BlendPredictor(["models/eucalyptus_v14.pkl", "models/eucalyptus_v15.pkl"]).run(farms)
# predicted_class, age_range, continuous_age_years/months, confidence,
# prob_Young/Mature/Old, harvest_detected, model_version
```

Optional public extraction (Planetary Computer, no key): `pip install -e ".[extract]"`, then `eucalyptus_age.extraction.extract_farms(gdf, "2019-06", "2026-05")`.

## Repository layout

```
eucalyptus_age/
  config.py       constants: indices, brackets, clip limits, gamma grids, harvest thresholds
  features.py     make_features_v14 / v15 (ported 1:1 from production), align()
  training.py     windows, label shift, augmentation, selection, SMOTE, stack, gamma, Ridge
  inference.py    BlendPredictor (any number of bundles), preprocess()
  harvest.py      NDVI-crash ∧ BSI-spike rule
  synthetic.py    schema-faithful synthetic farms
  extraction.py   optional Sentinel-1/2 monthly extraction (Planetary Computer)
scripts/          train_blend.py · predict.py · make_figures.py
results/          real aggregate metrics + model evolution
docs/images/      figures regenerated from results/
tests/            unit + end-to-end tests (run in CI on pandas 2 and 3)
```

## License

MIT
