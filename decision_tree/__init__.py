"""A decision tree classifier implemented from scratch with NumPy."""

from .data import FEATURE_NAMES, load_adult_data
from .model import DecisionTreeNumPy

__all__ = ["FEATURE_NAMES", "DecisionTreeNumPy", "load_adult_data"]
