"""
EpiCast utility functions.
"""
import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def get_data_path(filename):
    return os.path.join(DATA_DIR, filename)


def smooth(series, window=7):
    """Rolling average with min_periods=1 to handle edges."""
    return series.rolling(window=window, min_periods=1, center=False).mean()


def daily_from_cumulative(series):
    """Convert cumulative counts to daily new counts (clip negatives)."""
    return series.diff().clip(lower=0)


# Country name mappings between datasets
COUNTRY_REMAP_JHU_TO_OWID = {
    "US": "United States",
    "Korea, South": "South Korea",
    "Taiwan*": "Taiwan",
    "Czechia": "Czechia",
    "Burma": "Myanmar",
}

COUNTRY_REMAP_MOBILITY_TO_OWID = {
    "United States": "United States",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Cape Verde": "Cape Verde",
}


FOCUS_COUNTRIES = [
    "India", "United States", "Brazil", "Germany",
    "South Korea", "South Africa", "United Kingdom",
    "Japan", "France", "Italy"
]
