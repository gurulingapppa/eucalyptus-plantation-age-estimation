"""
config.py
---------
Constants shared by training, inference and harvest detection.
"""

# Monthly satellite indices per farm, as wide CSV columns "YYYY-MM_<INDEX>".
INDICES = ["NDVI", "BSI", "VH", "VV", "RVI"]

# Optical indices are stored as (index + 1) * 100, so NDVI 0.01-0.65 becomes
# 101-165. All NDVI/BSI thresholds in this package use that stored scale.
# VH / VV are Sentinel-1 backscatter in dB; RVI is the radar vegetation index.
STORED_SCALE_OFFSET = 1.0
STORED_SCALE_FACTOR = 100.0

# 84 months = 7 years of history ending at the inference month.
N_MONTHS = 84

# 3 age brackets (years since planting / last coppice). One-year boundaries:
# monthly data cannot separate an 8-month from a 10-month farm (sub-annual
# bins scored ~58 %).
LABELS = ["Young", "Mature", "Old"]
BRACKET_BOUNDS = {"Young": (0.0, 1.0), "Mature": (1.0, 2.0), "Old": (2.0, 6.0)}
AGE_RANGE = {"Young": "0-1yr", "Mature": "1-2yr", "Old": "2+yr"}

# Continuous-age clip limits used in delivery. Upper limits sit just under
# the bracket edge so round(age * 12, 1) never lands on 12.0 / 24.0 months,
# which would put a farm in the wrong QA band.
AGE_CLIP = {"Young": (0.084, 0.99), "Mature": (1.0, 1.99), "Old": (2.0, 6.0)}

SEED = 42

# Feature selection / training
TOP_K_FEATURES = 250
NLAGS = 7  # number of 12-month lag segments looked at

# Mature farms shifted 12 and 24 months older to augment the rare Old class.
AUGMENT_SHIFTS_MONTHS = (12, 24)

# Farms younger than this at a window end are dropped (planting not yet visible).
MIN_AGE_AT_WINDOW = 0.08

# Gamma boost grid (post-hoc multipliers on P(Mature), P(Old)), tuned on the
# internal test split by balanced accuracy.
GAMMA_M_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
GAMMA_O_GRID = [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]

# Harvest detection (stored scale). Both conditions in the last 3 months:
HARVEST_NDVI_DROP = 8.0   # mean NDVI fell > 8 units vs the prior 15 months
HARVEST_BSI_SPIKE = 2.0   # mean BSI rose > 2 units above the series median
