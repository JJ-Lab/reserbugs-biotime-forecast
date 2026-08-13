"""
Prepare a reproducible 100-series subset and enrich its monthly climate table with MODIS NDVI
using reserBUGS.

Run from the project root:

    python prepare_ndvi_subset_reserbugs_v3.py

Requirements:
    pip install git+https://github.com/JJ-Lab/reserBUGS.git

For MODIS/AppEEARS access you also need NASA Earthdata authentication configured.
See the reserBUGS README for interactive or .netrc authentication.

Outputs:
    data/reservoir_grid_test/selected_series_100.csv
    data/reservoir_grid_test/biotime_copernicus_monthly_100series.csv
    data/reservoir_grid_test/biotime_copernicus_monthly_100series_with_ndvi.csv
"""

from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from data_pipeline import (
    generate_merged_data,
    filter_series_complete_consecutive_years,
    filter_by_forecast_clean,
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
BIOTIME_PATH = Path("data/annual_guild_summary_consecutive_years_long.csv")
CLIMATE_PATH = Path("data/biotime_copernicus_monthly_all_sites.csv")
FORECAST_CLEAN_PATH = Path("data/forecast_clean.csv")

OUT_DIR = Path("data/reservoir_grid_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_SERIES_PATH = OUT_DIR / "selected_series_100.csv"
CLIMATE_SUBSET_PATH = OUT_DIR / "biotime_copernicus_monthly_100series.csv"
CLIMATE_NDVI_PATH = OUT_DIR / "biotime_copernicus_monthly_100series_with_ndvi.csv"

RANDOM_SEED = 1234
N_SERIES = 100
MIN_TOTAL_YEARS = 13
ID_COLS = ["STUDY_ID", "valid_name", "LATITUDE", "LONGITUDE"]


def make_series_id(df: pd.DataFrame) -> pd.Series:
    return (
        df["STUDY_ID"].astype(str)
        + "__" + df["valid_name"].astype(str)
        + "__" + df["LATITUDE"].astype(str)
        + "__" + df["LONGITUDE"].astype(str)
    )


def normalize_valid_time_to_month_start(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize valid_time to the first day of each month.

    reserBUGS' ModisDataRetriever converts climate_data["valid_time"] to
    strings like YYYY-MM-DD and writes NDVI only where that value equals the
    MODIS month start, e.g. 2020-01-01. This function makes the input table
    use the same convention before passing it to reserBUGS.
    """
    out = df.copy()
    if "valid_time" not in out.columns:
        raise ValueError("Climate data must contain a 'valid_time' column.")

    out["valid_time"] = (
        pd.to_datetime(out["valid_time"], errors="raise")
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    return out


def select_random_series() -> pd.DataFrame:
    """Use the same filters as the main pipeline, then select 100 series reproducibly."""
    merged = generate_merged_data(
        biotime_path=str(BIOTIME_PATH),
        climate_path=str(CLIMATE_PATH),
        output_path=None,
    )
    merged = filter_series_complete_consecutive_years(
        merged,
        min_years=MIN_TOTAL_YEARS,
    )
    merged = filter_by_forecast_clean(
        merged,
        historical_clean_path=str(FORECAST_CLEAN_PATH),
    )

    series_table = merged[ID_COLS].drop_duplicates().copy()
    series_table["series_id"] = make_series_id(series_table)
    series_table = series_table.sort_values("series_id").reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_SEED)
    n = min(N_SERIES, len(series_table))
    chosen_idx = rng.choice(series_table.index.to_numpy(), size=n, replace=False)
    selected = series_table.loc[chosen_idx].sort_values("series_id").reset_index(drop=True)
    selected.to_csv(SELECTED_SERIES_PATH, index=False)
    return selected


def subset_monthly_climate(selected: pd.DataFrame) -> pd.DataFrame:
    """Keep only monthly climate rows corresponding to the selected coordinates."""
    climate = pd.read_csv(CLIMATE_PATH)
    climate.columns = climate.columns.str.strip()

    # Make coordinate matching robust to tiny formatting differences.
    selected_keys = selected[["LATITUDE", "LONGITUDE"]].drop_duplicates().copy()
    selected_keys["lat_key"] = selected_keys["LATITUDE"].round(6)
    selected_keys["lon_key"] = selected_keys["LONGITUDE"].round(6)

    climate["lat_key"] = climate["latitude"].round(6)
    climate["lon_key"] = climate["longitude"].round(6)

    subset = climate.merge(
        selected_keys[["lat_key", "lon_key"]],
        on=["lat_key", "lon_key"],
        how="inner",
    ).drop(columns=["lat_key", "lon_key"])

    subset = normalize_valid_time_to_month_start(subset)

    # If the original valid_time had daily/hourly timestamps inside the same
    # month, normalizing can create duplicate site-month rows. Collapse them so
    # reserBUGS receives one row per site and month, matching Copernicus monthly
    # output.
    dedup_cols = ["valid_time", "latitude", "longitude"]
    if "site_id" in subset.columns:
        dedup_cols = ["site_id"] + dedup_cols
    subset = (
        subset
        .sort_values(dedup_cols)
        .drop_duplicates(subset=dedup_cols, keep="first")
        .reset_index(drop=True)
    )

    subset.to_csv(CLIMATE_SUBSET_PATH, index=False)
    return subset


def retrieve_ndvi_with_reserbugs(climate_subset: pd.DataFrame) -> pd.DataFrame:
    """
    Add MODIS NDVI with reserBUGS without downloading Copernicus again.

    reserBUGS' ModisDataRetriever expects a values_dict with one entry per site.
    CopernicusDataRetriever normally creates that structure, but here we already
    have monthly Copernicus data in biotime_copernicus_monthly_all_sites.csv, so
    we manually build the same structure and pass the existing monthly table as
    climate_data.
    """
    warnings.filterwarnings("ignore", category=FutureWarning, module="earthaccess")

    try:
        from reserbugs.data import ModisDataRetriever, ModisRetrieverConfig
    except ImportError as exc:
        raise ImportError(
            "reserBUGS is not installed. Install it with:\n"
            "    pip install git+https://github.com/JJ-Lab/reserBUGS.git"
        ) from exc

    climate_subset = climate_subset.copy()
    climate_subset.columns = climate_subset.columns.str.strip()
    climate_subset = normalize_valid_time_to_month_start(climate_subset)

    required = ["valid_time", "latitude", "longitude"]
    missing = [c for c in required if c not in climate_subset.columns]
    if missing:
        raise ValueError(f"Climate subset is missing required columns: {missing}")

    config = ModisRetrieverConfig(
        local_path=OUT_DIR / "modis",
        auth_strategy="interactive",  # change to "netrc" if Earthdata is configured in ~/.netrc
        cleanup_downloads=True,
        cleanup_only_hdf=False,
    )

    # Build one reserBUGS site per original site_id when available.
    # If site_id does not exist, fall back to unique lat/lon pairs.
    if "site_id" in climate_subset.columns:
        group_cols = ["site_id", "latitude", "longitude"]
    else:
        group_cols = ["latitude", "longitude"]

    values_dict = {}
    site_name_to_original_site_id = {}

    for key, site_df in climate_subset.groupby(group_cols, dropna=False):
        if len(group_cols) == 3:
            site_id, lat, lon = key
            original_site_id = site_id
            site_name = str(site_id)
        else:
            lat, lon = key
            original_site_id = f"site_{lat}_{lon}"
            site_name = original_site_id

        site_name = site_name.replace("/", "_").replace(" ", "_")
        site_name_to_original_site_id[site_name] = original_site_id

        # Keep only columns that describe the monthly environmental time series.
        # Do not pass site_id inside climate_data; reserBUGS handles one site at a time.
        climate_data = (
            site_df
            .drop(columns=["site_id"], errors="ignore")
            .sort_values("valid_time")
            .drop_duplicates(subset=["valid_time"], keep="first")
            .reset_index(drop=True)
        )

        values_dict[site_name] = {
            "latitude": float(lat),
            "longitude": float(lon),
            "min_year": int(climate_data["valid_time"].dt.year.min()),
            "max_year": int(climate_data["valid_time"].dt.year.max()),
            "climate_data": climate_data,
        }

    #print(f"Retrieving MODIS NDVI for {len(values_dict)} unique sites...")
    print(f"Retrieving MODIS NDVI for {len(values_dict)} unique sites...", flush=True)
    
    modis = ModisDataRetriever(
        values_dict,
        config=config,
        copy_input=True,
    )

    print(
        f"Starting MODIS download/extraction for "
        f"{len(values_dict)} sites...",
        flush=True,
    )
    
    values_with_ndvi = modis.retrieve_data()

    print(
        "MODIS retrieval finished successfully.",
        flush=True,
    )

    frames = []
    for site_name, payload in values_with_ndvi.items():
        df = payload["climate_data"].copy()
        df["site_id"] = site_name_to_original_site_id.get(site_name, site_name)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(CLIMATE_NDVI_PATH, index=False)
    return out

def main() -> None:
    selected = select_random_series()
    print(f"Selected {len(selected)} series -> {SELECTED_SERIES_PATH}")

    climate_subset = subset_monthly_climate(selected)
    print(f"Monthly climate subset rows: {len(climate_subset)} -> {CLIMATE_SUBSET_PATH}")

    climate_with_ndvi = retrieve_ndvi_with_reserbugs(climate_subset)
    ndvi_cols = [c for c in climate_with_ndvi.columns if "ndvi" in c.lower()]
    print(f"NDVI columns: {ndvi_cols}")
    print(f"Saved NDVI-enriched climate subset -> {CLIMATE_NDVI_PATH}")


if __name__ == "__main__":
    main()
