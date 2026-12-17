"""Eucalyptus plantation age estimation (Young / Mature / Old) and harvest
detection from monthly Sentinel-1/2 time series."""
from .config import INDICES, LABELS
from .features import make_features_v14, make_features_v15, months_from_columns
from .harvest import compute_harvest_flag
from .inference import BlendPredictor, preprocess
from .synthetic import make_synthetic_farms, month_list

__all__ = ["INDICES", "LABELS", "make_features_v14", "make_features_v15", "months_from_columns",
           "compute_harvest_flag", "BlendPredictor", "preprocess", "make_synthetic_farms", "month_list"]
__version__ = "1.0.0"
