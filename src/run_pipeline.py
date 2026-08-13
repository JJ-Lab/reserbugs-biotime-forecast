import os
import pandas as pd

from data_pipeline import (
    generate_merged_data,
    filter_series_complete_consecutive_years,
    filter_by_forecast_clean
)

from forecast_pipeline import process_one_series

from models.mean_model import MeanModel
from models.persistence_model import PersistenceModel
from models.random_walk_drift_model import RandomWalkDriftModel
from models.ar1_model import AR1Model
from models.auto_arima_model import AutoARIMAModel
from models.tweedie_glm_lag_model import TweedieGLMLagModel
from models.random_forest_quantile_model import RandomForestQuantileModel
from models.biotic_reservoir_model import BioticReservoirModel
from models.reservoir_full_model import ReservoirModel


BIOTIME_PATH = "data/annual_guild_summary_consecutive_years_long.csv"
CLIMATE_PATH = "data/biotime_copernicus_monthly_all_sites.csv"

MERGED_PATH = "data/merged_data.csv"

RESULTS_DIR = "results"
HIST_PATH = os.path.join(RESULTS_DIR, "historical_all_series.csv")
FORECAST_PATH = os.path.join(RESULTS_DIR, "forecast_all_series.csv")


def mean_model_factory():
    return MeanModel()

def persistence_model_factory():
    return PersistenceModel()

def random_walk_drift_model_factory():
    return RandomWalkDriftModel()

def ar1_model_factory():
    return AR1Model()

def auto_arima_model_factory():
    return AutoARIMAModel(
        seasonal=False,
        max_p=3,
        max_q=3,
        max_d=2,
        information_criterion="aicc",
    )

def random_forest_quantile_model_factory():
    return RandomForestQuantileModel(
        n_estimators=500,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=1234,
        n_jobs=-1,
        lag_col="ABUNDANCE_lag1",
    )
    
def tweedie_glm_lag_model_factory():
    return TweedieGLMLagModel(
        power=1.5,
        alpha=1e-4,
        max_iter=10000,
        n_lags=1
    )
    
def biotic_reservoir_model_factory():
    return BioticReservoirModel(
        reservoir_size=2000,
        family="tweedie",
        n_lags=1,
        n_jobs=-1,
    )

def reservoir_model_factory():
    return ReservoirModel(
        reservoir_size=2000,
        family="tweedie",
        n_lags=1,
        n_jobs=-1,
    )

def get_model_factory(model_name):
    if model_name == "mean":
        return mean_model_factory

    if model_name == "persistence":
        return persistence_model_factory

    if model_name == "random_walk_drift":
        return random_walk_drift_model_factory

    if model_name == "ar1":
        return ar1_model_factory

    if model_name == "auto_arima":
        return auto_arima_model_factory

    if model_name == "tweedie_glm_lag":
        return tweedie_glm_lag_model_factory

    if model_name == "random_forest":
        return random_forest_quantile_model_factory

    if model_name == "reservoir_biotic":
        return biotic_reservoir_model_factory

    if model_name == "reservoir":
        return reservoir_model_factory

    raise ValueError(f"Unknown model: {model_name}")


def main():
    os.makedirs("data", exist_ok=True)

    # MODEL_NAME = "mean"
    # MODEL_NAME = "persistence"
    # MODEL_NAME = "random_walk_drift"
    # MODEL_NAME = "ar1"
    # MODEL_NAME = "auto_arima"
    # MODEL_NAME = "random_forest"
    MODEL_NAME = "tweedie_glm_lag"
    # MODEL_NAME = "reservoir_biotic"
    # MODEL_NAME = "reservoir"

    RESULTS_DIR = os.path.join("results", MODEL_NAME)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    HIST_PATH = os.path.join(RESULTS_DIR, f"historical_{MODEL_NAME}.csv")
    FORECAST_PATH = os.path.join(RESULTS_DIR, f"forecast_{MODEL_NAME}.csv")
    SAMPLES_PATH = os.path.join(RESULTS_DIR, f"forecast_samples_{MODEL_NAME}.csv")

    model_factory = get_model_factory(MODEL_NAME)

    merged_data = generate_merged_data(
        biotime_path="data/annual_guild_summary_consecutive_years_long.csv",
        climate_path="data/biotime_copernicus_monthly_all_sites.csv",
        output_path="data/merged_data.csv",
    )

    merged_data = filter_series_complete_consecutive_years(
        merged_data,
        min_years=10,
    )

    merged_data = filter_by_forecast_clean(
        merged_data,
        historical_clean_path="data/forecast_clean.csv",
    )

    cols = [
        "STUDY_ID", "valid_name", "YEAR", "ABUNDANCE",
        "LATITUDE", "LONGITUDE",
        "tp", "u10", "v10", "t2m", "lai_hv", "lai_lv"
    ]
    
    merged_data[cols].to_csv("data/merged_data_debug_small.csv", index=False)

    groups = merged_data.groupby([
        "STUDY_ID",
        "valid_name",
        "LATITUDE",
        "LONGITUDE",
    ])

    first_hist = True
    first_forecast = True

    for key, group in groups:
        if len(group) < 10:
            continue

        df_hist, df_forecast, df_samples = process_one_series(
            group=group,
            model_factory=model_factory,
            forecast_steps=5,
            min_train_years=5,
            model_name=MODEL_NAME
        )

        if (
            df_hist is None
            or df_forecast is None
            or df_samples is None
        ):
            continue
        
        df_hist["model_name"] = MODEL_NAME
        df_forecast["model_name"] = MODEL_NAME
        
        df_hist.to_csv(
            HIST_PATH,
            mode="a",
            header=not os.path.exists(HIST_PATH),
            index=False
        )
        
        df_forecast.to_csv(
            FORECAST_PATH,
            mode="a",
            header=not os.path.exists(FORECAST_PATH),
            index=False
        )

        df_samples.to_csv(
            SAMPLES_PATH,
            mode="a",
            header=not os.path.exists(SAMPLES_PATH),
            index=False
        )

        study_id, species, lat, lon = key
        print(f"Finished {MODEL_NAME}: {study_id} - {species} - {lat}, {lon}")


if __name__ == "__main__":
    main()