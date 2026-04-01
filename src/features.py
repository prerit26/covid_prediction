"""
EpiCast — Data cleaning, merging, and feature engineering.

Produces a master dataframe: one row per (country, date) with:
  - case/death counts (daily, smoothed, cumulative)
  - OWID covariates (vaccination, stringency, reproduction_rate, demographics)
  - Google Mobility indices (country-level averages)
  - Engineered features (Rt proxy, case acceleration, wave detection)
"""

import os
import pandas as pd
import numpy as np
from src.utils import (
    get_data_path, smooth, daily_from_cumulative,
    COUNTRY_REMAP_JHU_TO_OWID, FOCUS_COUNTRIES
)


# ── 1. Load & clean JHU ─────────────────────────────────────────────────────

def load_jhu(path=None):
    """
    Load JHU aggregated CSV (wide format) and melt to long format.
    Returns: DataFrame with columns [country, date, confirmed_cumulative, new_cases, new_cases_smooth]
    """
    if path is None:
        path = get_data_path("jhu_aggregated.csv")

    df = pd.read_csv(path)
    # Melt wide → long
    id_col = "Country/Region"
    date_cols = [c for c in df.columns if c != id_col]
    df_long = df.melt(id_vars=id_col, value_vars=date_cols,
                      var_name="date_str", value_name="confirmed_cumulative")
    df_long.rename(columns={id_col: "country"}, inplace=True)

    # Parse dates
    df_long["date"] = pd.to_datetime(df_long["date_str"], format="mixed")
    df_long.drop(columns=["date_str"], inplace=True)
    df_long.sort_values(["country", "date"], inplace=True)

    # Remap country names
    df_long["country"] = df_long["country"].replace(COUNTRY_REMAP_JHU_TO_OWID)

    # Daily new cases
    df_long["new_cases"] = df_long.groupby("country")["confirmed_cumulative"].transform(
        lambda x: x.diff().clip(lower=0)
    )
    df_long["new_cases_smooth"] = df_long.groupby("country")["new_cases"].transform(
        lambda x: smooth(x, 7)
    )

    return df_long[["country", "date", "confirmed_cumulative", "new_cases", "new_cases_smooth"]]


# ── 2. Load & clean OWID ────────────────────────────────────────────────────

def load_owid(path=None):
    """
    Load OWID filtered CSV.
    Returns: DataFrame with covariates keyed on (location, date).
    """
    if path is None:
        path = get_data_path("owid_filtered.csv")

    df = pd.read_csv(path)
    df.rename(columns={"location": "country"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df.sort_values(["country", "date"], inplace=True)

    # Forward-fill slow-changing features within each country
    fill_cols = [
        "stringency_index", "people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred", "reproduction_rate",
        "positive_rate", "population", "population_density",
        "median_age", "gdp_per_capita", "hospital_beds_per_thousand"
    ]
    for col in fill_cols:
        if col in df.columns:
            df[col] = df.groupby("country")[col].transform(lambda x: x.ffill())

    keep = ["country", "date", "iso_code", "continent",
            "new_cases_smoothed", "total_cases", "total_deaths",
            "new_deaths_smoothed", "reproduction_rate", "population",
            "stringency_index", "people_vaccinated_per_hundred",
            "people_fully_vaccinated_per_hundred", "positive_rate",
            "population_density", "median_age", "gdp_per_capita",
            "hospital_beds_per_thousand", "hosp_patients_per_million",
            "icu_patients_per_million"]
    keep = [c for c in keep if c in df.columns]
    return df[keep]


# ── 3. Load & clean Mobility ────────────────────────────────────────────────

def load_mobility(path=None):
    """
    Load Google Mobility CSV (pre-filtered national-level).
    Returns: DataFrame with columns [country, date, mob_retail, mob_grocery, mob_parks,
             mob_transit, mob_workplaces, mob_residential]
    """
    if path is None:
        # Prefer the pre-extracted national file
        national_path = get_data_path("mobility_national.csv")
        if os.path.exists(national_path):
            path = national_path
        else:
            path = get_data_path("Global_Mobility_Report.csv")

    df = pd.read_csv(path)

    # If using the full file, filter to national level
    if "sub_region_1" in df.columns:
        df_country = df[df["sub_region_1"].isna()].copy()
        df_country.drop(columns=["sub_region_1"], errors="ignore", inplace=True)
    else:
        df_country = df.copy()

    rename_map = {
        "country_region": "country",
        "retail_and_recreation_percent_change_from_baseline": "mob_retail",
        "grocery_and_pharmacy_percent_change_from_baseline": "mob_grocery",
        "parks_percent_change_from_baseline": "mob_parks",
        "transit_stations_percent_change_from_baseline": "mob_transit",
        "workplaces_percent_change_from_baseline": "mob_workplaces",
        "residential_percent_change_from_baseline": "mob_residential",
    }
    df_country.rename(columns=rename_map, inplace=True)
    df_country["date"] = pd.to_datetime(df_country["date"])

    # Smooth mobility
    mob_cols = [c for c in df_country.columns if c.startswith("mob_")]
    for col in mob_cols:
        df_country[col] = df_country.groupby("country")[col].transform(
            lambda x: smooth(x, 7)
        )

    return df_country


# ── 4. Merge into master dataframe ──────────────────────────────────────────

def build_master(jhu_df=None, owid_df=None, mobility_df=None):
    """
    Merge JHU + OWID + Mobility into one master dataframe.
    Each row = (country, date) with all features.
    """
    if jhu_df is None:
        jhu_df = load_jhu()
    if owid_df is None:
        owid_df = load_owid()
    if mobility_df is None:
        mobility_df = load_mobility()

    # Merge JHU + OWID
    master = pd.merge(jhu_df, owid_df, on=["country", "date"], how="left")

    # Merge mobility
    master = pd.merge(master, mobility_df, on=["country", "date"], how="left")

    # ── Engineered features ──
    # Case acceleration (second derivative of smoothed cases)
    master["case_acceleration"] = master.groupby("country")["new_cases_smooth"].transform(
        lambda x: x.diff()
    )

    # Days since first case per country
    first_case = master[master["new_cases"] > 0].groupby("country")["date"].min()
    master = master.merge(first_case.rename("first_case_date"), on="country", how="left")
    master["days_since_first_case"] = (master["date"] - master["first_case_date"]).dt.days
    master.drop(columns=["first_case_date"], inplace=True)

    # Composite mobility index (average of non-residential mobility)
    mob_cols = ["mob_retail", "mob_grocery", "mob_transit", "mob_workplaces"]
    existing_mob = [c for c in mob_cols if c in master.columns]
    if existing_mob:
        master["mob_composite"] = master[existing_mob].mean(axis=1)

    # Vaccination: fill NaN with 0 (before vaccines existed)
    for vc in ["people_vaccinated_per_hundred", "people_fully_vaccinated_per_hundred"]:
        if vc in master.columns:
            master[vc] = master[vc].fillna(0)

    # Stringency: fill NaN with 0
    if "stringency_index" in master.columns:
        master["stringency_index"] = master["stringency_index"].fillna(0)

    # Sort
    master.sort_values(["country", "date"], inplace=True)
    master.reset_index(drop=True, inplace=True)

    return master


def get_country_data(master, country):
    """Extract data for a single country."""
    return master[master["country"] == country].copy().reset_index(drop=True)


# ── 5. CLI entry point ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Building master dataframe...")
    master = build_master()
    out = get_data_path("master.csv")
    master.to_csv(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {master.shape}")
    print(f"Countries: {master['country'].nunique()}")
    print(f"Date range: {master['date'].min()} to {master['date'].max()}")
    print(f"\nColumns: {list(master.columns)}")
    print(f"\nSample (India, last 5 rows):")
    india = master[master["country"] == "India"].tail()
    print(india[["country", "date", "new_cases_smooth", "stringency_index",
                  "mob_composite", "people_vaccinated_per_hundred"]].to_string())
