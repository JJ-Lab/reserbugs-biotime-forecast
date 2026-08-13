"""
Grid test for ReservoirModel hyperparameters on the 100-series subset created by
prepare_ndvi_subset_reserbugs.py / prepare_ndvi_subset_reserbugs_v3.py.

Run from the project root, next to your data/ and models/ folders:

    python run_reservoir_grid_test_subset_no_ndvi.py

Inputs expected from the subset-preparation script:
    data/reservoir_grid_test/selected_series_100.csv
    data/reservoir_grid_test/biotime_copernicus_monthly_100series.csv

Outputs are written to:
    results/reservoir_grid_test_no_ndvi/

Main outputs:
    - forecast_reservoir_grid_test_no_ndvi.csv
    - summary_reservoir_grid_test_no_ndvi.csv
    - selected_series_reservoir_grid_test_no_ndvi.csv
    - failed_runs_reservoir_grid_test_no_ndvi.csv

Notes:
    - Uses the same split as the current pipeline: last 5 years as test.
    - Does not use NDVI.
    - Uses only these grid parameters:
        reservoir_size, n_lags, spectral_radius, leaking_rate
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from data_pipeline import (
    filter_by_forecast_clean,
    filter_series_complete_consecutive_years,
    generate_merged_data,
)
from forecast_pipeline import process_one_series
from models.reservoir_full_model import ReservoirModel


# ---------------------------------------------------------------------
# Paths and experiment settings
# ---------------------------------------------------------------------
BIOTIME_PATH = "data/annual_guild_summary_consecutive_years_long.csv"
FORECAST_CLEAN_PATH = "data/forecast_clean.csv"

# Created by prepare_ndvi_subset_reserbugs.py / v3.
SUBSET_DIR = Path("data/reservoir_grid_test")
SELECTED_SERIES_INPUT_PATH = SUBSET_DIR / "selected_series_100.csv"
CLIMATE_SUBSET_PATH = SUBSET_DIR / "biotime_copernicus_monthly_100series.csv"

TEST_NAME = "reservoir_grid_test_no_ndvi"
RESULTS_DIR = Path("results") / TEST_NAME
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_PATH = RESULTS_DIR / f"forecast_{TEST_NAME}.csv"
SUMMARY_PATH = RESULTS_DIR / f"summary_{TEST_NAME}.csv"
SELECTED_SERIES_OUTPUT_PATH = RESULTS_DIR / f"selected_series_{TEST_NAME}.csv"
FAILED_PATH = RESULTS_DIR / f"failed_runs_{TEST_NAME}.csv"

SAVE_SAMPLES = False
SAMPLES_PATH = RESULTS_DIR / f"forecast_samples_{TEST_NAME}.csv"

RANDOM_SEED = 1234
FORECAST_STEPS = 5
MIN_TRAIN_YEARS = 5
MIN_TOTAL_YEARS = 13

# Screening setting. 500 is very expensive because each path refits one reservoir.
# Recommended workflow:
#   1) N_PATHS = 100 or 200 for the full grid.
#   2) Rerun the best few configurations with N_PATHS = 500.
N_PATHS = 500
N_JOBS = -1

GRID = {
    "reservoir_size": [100, 250, 500, 2000],
    "n_lags": [1, 2, 3],
    "spectral_radius": [0.7, 0.9, 1.1],
    "leaking_rate": [0.3, 0.6, 1.0],
}

BASE_FEATURES = ["tp", "u10", "v10", "t2m", "lai_hv", "lai_lv"]
ID_COLS = ["STUDY_ID", "valid_name", "LATITUDE", "LONGITUDE"]
REQUIRED_MODEL_COLS = ID_COLS + ["YEAR", "ABUNDANCE"]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def make_series_id(df: pd.DataFrame) -> pd.Series:
    name_col = "valid_name" if "valid_name" in df.columns else "species"
    return (
        df["STUDY_ID"].astype(str)
        + "__" + df[name_col].astype(str)
        + "__" + df["LATITUDE"].astype(str)
        + "__" + df["LONGITUDE"].astype(str)
    )


def load_selected_series_ids() -> set[str]:
    if not SELECTED_SERIES_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing selected-series file: {SELECTED_SERIES_INPUT_PATH}\n"
            "Run prepare_ndvi_subset_reserbugs.py / prepare_ndvi_subset_reserbugs_v3.py first."
        )

    selected = pd.read_csv(SELECTED_SERIES_INPUT_PATH)
    selected.columns = selected.columns.str.strip()

    missing = [c for c in ID_COLS if c not in selected.columns]
    if missing:
        raise ValueError(
            f"Selected-series file is missing columns: {missing}. "
            f"Expected: {ID_COLS}"
        )

    selected = selected[ID_COLS].drop_duplicates().copy()
    selected["series_id"] = make_series_id(selected)
    selected.to_csv(SELECTED_SERIES_OUTPUT_PATH, index=False)
    return set(selected["series_id"])


def load_subset_merged_data() -> pd.DataFrame:
    if not CLIMATE_SUBSET_PATH.exists():
        raise FileNotFoundError(
            f"Missing climate subset file: {CLIMATE_SUBSET_PATH}\n"
            "Run prepare_ndvi_subset_reserbugs.py / prepare_ndvi_subset_reserbugs_v3.py first."
        )

    selected_ids = load_selected_series_ids()

    merged_data = generate_merged_data(
        biotime_path=BIOTIME_PATH,
        climate_path=str(CLIMATE_SUBSET_PATH),
        output_path=None,
    )

    merged_data = filter_series_complete_consecutive_years(
        merged_data,
        min_years=MIN_TOTAL_YEARS,
    )

    merged_data = filter_by_forecast_clean(
        merged_data,
        historical_clean_path=FORECAST_CLEAN_PATH,
    )

    merged_data = merged_data.copy()
    merged_data["series_id"] = make_series_id(merged_data)
    merged_data = merged_data[merged_data["series_id"].isin(selected_ids)].copy()

    print(f"Selected series requested: {len(selected_ids)}")
    print(f"Selected series available after filters: {merged_data['series_id'].nunique()}")

    return merged_data.drop(columns=["series_id"])


def feature_subset(group: pd.DataFrame) -> pd.DataFrame:
    cols = REQUIRED_MODEL_COLS + BASE_FEATURES
    missing = [c for c in cols if c not in group.columns]
    if missing:
        raise ValueError(f"Missing required columns for this run: {missing}")

    out = group[cols].copy()
    out = out.dropna(subset=BASE_FEATURES + ["ABUNDANCE"])
    return out


def make_reservoir_factory(
    reservoir_size: int,
    n_lags: int,
    spectral_radius: float,
    leaking_rate: float,
):
    def factory():
        return ReservoirModel(
            reservoir_size=reservoir_size,
            family="tweedie",
            n_lags=n_lags,
            spectral_radius=spectral_radius,
            leaking_rate=leaking_rate,
            input_scaling=0.1,
            sr_range=(max(0.01, spectral_radius - 0.05), spectral_radius + 0.05),
            lr_range=(max(0.01, leaking_rate - 0.10), min(1.0, leaking_rate + 0.10)),
            input_scaling_range=(0.07, 0.13),
            n_jobs=N_JOBS,
        )

    return factory


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------
def main() -> None:
    for path in [FORECAST_PATH, SUMMARY_PATH, FAILED_PATH, SAMPLES_PATH]:
        if path.exists():
            path.unlink()

    selected_data = load_subset_merged_data()
    groups = list(selected_data.groupby(ID_COLS))
    print(f"Series to run: {len(groups)}")

    grid_rows = [
        dict(zip(GRID.keys(), values))
        for values in itertools.product(*GRID.values())
    ]
    print(f"Grid configurations: {len(grid_rows)}")
    print(f"N_PATHS per series/configuration: {N_PATHS}")

    failures: list[dict] = []

    for cfg_i, cfg in enumerate(grid_rows, start=1):
        model_name = (
            f"reservoir_grid"
            f"__size_{cfg['reservoir_size']}"
            f"__lags_{cfg['n_lags']}"
            f"__sr_{cfg['spectral_radius']}"
            f"__lr_{cfg['leaking_rate']}"
        )

        print(f"[{cfg_i}/{len(grid_rows)}] {model_name}", flush=True)

        model_factory = make_reservoir_factory(
            reservoir_size=cfg["reservoir_size"],
            n_lags=cfg["n_lags"],
            spectral_radius=cfg["spectral_radius"],
            leaking_rate=cfg["leaking_rate"],
        )

        for key, group in groups:
            try:
                group_model = feature_subset(group)

                if len(group_model) < 10:
                    failures.append({**cfg, "series_key": str(key), "reason": "fewer than 10 usable rows"})
                    continue

                df_hist, df_forecast, df_samples = process_one_series(
                    group=group_model,
                    model_factory=model_factory,
                    forecast_steps=FORECAST_STEPS,
                    min_train_years=MIN_TRAIN_YEARS,
                    model_name=model_name,
                    n_paths=N_PATHS,
                    base_seed=RANDOM_SEED,
                )

                if df_forecast is None:
                    failures.append({**cfg, "series_key": str(key), "reason": "process_one_series returned None"})
                    continue

                for k, v in cfg.items():
                    df_forecast[k] = v
                    if SAVE_SAMPLES and df_samples is not None:
                        df_samples[k] = v

                df_forecast["test_name"] = TEST_NAME

                df_forecast.to_csv(
                    FORECAST_PATH,
                    mode="a",
                    header=not FORECAST_PATH.exists(),
                    index=False,
                )

                if SAVE_SAMPLES and df_samples is not None:
                    df_samples["test_name"] = TEST_NAME
                    df_samples.to_csv(
                        SAMPLES_PATH,
                        mode="a",
                        header=not SAMPLES_PATH.exists(),
                        index=False,
                    )

            except Exception as e:
                failures.append({**cfg, "series_key": str(key), "reason": f"{type(e).__name__}: {e}"})
                continue

        if failures:
            pd.DataFrame(failures).to_csv(FAILED_PATH, index=False)

    if FORECAST_PATH.exists():
        forecast = pd.read_csv(FORECAST_PATH)

        group_cols = ["reservoir_size", "n_lags", "spectral_radius", "leaking_rate"]
        metric_cols = [
            c for c in [
                "absolute_error", "squared_error", "rmse_step",
                "CRPS", "DSS", "IntervalScore",
                "mean_type_s_error", "type_m_mean",
                "path_success_rate",
                "n_valid_paths", "n_diverged_paths",
            ]
            if c in forecast.columns
        ]

        summary = (
            forecast
            .groupby(group_cols, dropna=False)
            .agg(
                n_forecast_rows=("YEAR", "size"),
                n_series=("STUDY_ID", "nunique"),
                **{f"mean_{c}": (c, "mean") for c in metric_cols},
                **{f"median_{c}": (c, "median") for c in metric_cols},
            )
            .reset_index()
        )

        sort_col = "mean_CRPS" if "CRPS" in metric_cols else "mean_rmse_step"
        summary = summary.sort_values(sort_col)
        summary.to_csv(SUMMARY_PATH, index=False)

        print(f"Forecast saved to: {FORECAST_PATH}")
        print(f"Summary saved to: {SUMMARY_PATH}")
    else:
        print("No forecast output was created.")

    if failures:
        pd.DataFrame(failures).to_csv(FAILED_PATH, index=False)
        print(f"Failures saved to: {FAILED_PATH}")


if __name__ == "__main__":
    main()
