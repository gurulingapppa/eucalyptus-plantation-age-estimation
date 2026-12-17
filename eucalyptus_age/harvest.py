"""
harvest.py
----------
Rule-based recent-harvest flag. A eucalyptus coupe that has just been
clear-felled shows two things at once in the last 3 months:

  1. NDVI crash  - mean NDVI fell > 8 stored units vs the prior 15 months
  2. BSI spike   - mean BSI is > 2 stored units above the series median

Both must hold (NDVI alone also drops in a dry season; BSI alone also rises
after ploughing of a neighbouring crop). The flag is only *delivered* for
farms predicted Young: a harvested coupe restarts its age clock, so a
harvest=1 next to a Mature/Old age would contradict itself.
"""
import numpy as np

from .config import HARVEST_BSI_SPIKE, HARVEST_NDVI_DROP
from .features import fill_nan


def harvest_signals(ndvi, bsi):
    """Return (ndvi_drop, bsi_spike) for one farm's stored-scale series."""
    nd, bs = fill_nan(ndvi), fill_nan(bsi)
    recent = float(np.mean(nd[-3:]))
    prior = float(np.mean(nd[-18:-3])) if len(nd) >= 18 else float(np.mean(nd[:-3]))
    return prior - recent, float(np.mean(bs[-3:])) - float(np.median(bs))


def compute_harvest_flag(row, months, ndvi_drop=HARVEST_NDVI_DROP, bsi_spike=HARVEST_BSI_SPIKE):
    nd = [row.get(f"{m}_NDVI", np.nan) for m in months]
    bs = [row.get(f"{m}_BSI", np.nan) for m in months]
    if len(nd) < 9:
        return 0
    drop, spike = harvest_signals(nd, bs)
    return int(drop > ndvi_drop and spike > bsi_spike)


def harvest_flags(df, months, predicted_class=None):
    """Vectorised over a DataFrame. If predicted_class is given, zero the flag
    for every farm not predicted Young."""
    flags = np.array([compute_harvest_flag(r, months) for r in df.to_dict(orient="records")], dtype=int)
    if predicted_class is not None:
        flags = np.where(np.asarray(predicted_class) == "Young", flags, 0)
    return flags
