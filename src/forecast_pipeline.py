import numpy as np
import pandas as pd
import hashlib

from metrics import (
    compute_basic_errors,
    compute_ensemble_metrics,
    compute_distribution_shape_metrics,
)

DROP_COLUMNS = [
    "YEAR",
    "ABUNDANCE",
    "valid_name",
    "STUDY_ID",
    "LATITUDE",
    "LONGITUDE",
]


def stable_seed(series_id, base_seed=1234):
    h = hashlib.md5(series_id.encode()).hexdigest()
    return base_seed + int(h[:8], 16)
    

def prepare_train_test(group, forecast_steps=5):
    group = group.sort_values("YEAR").reset_index(drop=True)

    cutoff_year = group["YEAR"].max() - forecast_steps

    train_data = group[group["YEAR"] <= cutoff_year].copy()
    test_data = group[group["YEAR"] > cutoff_year].copy()

    if len(train_data) < 2 or len(test_data) < 1:
        return None

    X_train = train_data.drop(columns=DROP_COLUMNS)
    y_train = train_data["ABUNDANCE"]

    X_test = test_data.drop(columns=DROP_COLUMNS)
    y_test = test_data["ABUNDANCE"]

    return train_data, test_data, X_train, y_train, X_test, y_test


def process_one_series(
    group,
    model_factory,
    forecast_steps=5,
    min_train_years=5,
    model_name="model",
    n_paths=500,
    base_seed=1234,
):

    prepared = prepare_train_test(group, forecast_steps=forecast_steps)

    if prepared is None:
        return None, None, None

    train_data, test_data, X_train, y_train, X_test, y_test = prepared

    series_id = (
        str(train_data["STUDY_ID"].iloc[0])
        + "__" + str(train_data["valid_name"].iloc[0])
        + "__" + str(train_data["LATITUDE"].iloc[0])
        + "__" + str(train_data["LONGITUDE"].iloc[0])
    )

    seed = stable_seed(series_id, base_seed)

    if len(train_data) < min_train_years:
        return None, None, None

    model = model_factory()
    try:
        model.fit(X_train, y_train)
    except Exception as e:
        print(f"Skipping series due to model failure: {e}")
        return None, None, None

    n_valid_paths = np.nan
    n_diverged_paths = np.nan
     
    # Ensemble-capable models
    if hasattr(model, "sample_paths"):

        try:
            n_lags = getattr(model, "n_lags", 1)
            preds, stats = model.sample_paths(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                Y_init = y_train.iloc[-n_lags:],#Y_init=y_train.iloc[-1:],
                N=n_paths,
                base_seed=seed,
            )
        except Exception as e:
            print(f"Skipping series due to forecast failure: {e}")
            return None, None, None

        pred_mean = stats["mean"]
        pred_q05 = stats["quantiles"][0.05]
        pred_q50 = stats["quantiles"][0.5]
        pred_q95 = stats["quantiles"][0.95]
        n_valid_paths = stats.get("n_valid_paths", np.nan)
        n_diverged_paths = stats.get("n_diverged_paths", np.nan)

    # Deterministic fallback
    else:
        try:
            n_lags = getattr(model, "n_lags", 1)
            y_pred = model.predict(X_test, Y_init = y_train.iloc[-n_lags:]) #Y_init=y_train.iloc[-1:])
        except TypeError:
            y_pred = model.predict(X_test)

        preds = np.asarray(y_pred).reshape(1, -1)

        pred_mean = y_pred
        pred_q05 = y_pred
        pred_q50 = y_pred
        pred_q95 = y_pred

    df_hist = train_data[
        [
            "STUDY_ID", "valid_name", "YEAR", "ABUNDANCE",
            "LATITUDE", "LONGITUDE",
            "tp", "u10", "v10", "t2m", "lai_hv", "lai_lv",
        ]
    ].copy().rename(columns={"valid_name": "species"})

    df_forecast = test_data[
        [
            "STUDY_ID", "valid_name", "YEAR",
            "ABUNDANCE", "LATITUDE", "LONGITUDE",
        ]
    ].copy().rename(columns={
        "valid_name": "species",
        "ABUNDANCE": "real_ABUNDANCE",
    })

    last_train_year = train_data["YEAR"].max()
    df_forecast["relative_YEAR"] = df_forecast["YEAR"] - last_train_year

    df_forecast["model_name"] = model_name
    df_forecast["predicted_ABUNDANCE"] = pred_q50
    df_forecast["pred_mean"] = pred_mean
    df_forecast["pred_q05"] = pred_q05
    df_forecast["pred_q50"] = pred_q50
    df_forecast["pred_q95"] = pred_q95
    df_forecast["n_valid_paths"] = n_valid_paths
    df_forecast["n_diverged_paths"] = n_diverged_paths
    df_forecast["path_success_rate"] = (
        n_valid_paths / (n_valid_paths + n_diverged_paths)
        if (n_valid_paths + n_diverged_paths) > 0
        else np.nan
    )

    errors = compute_basic_errors(y_test, pred_q50)

    ensemble_metrics = compute_ensemble_metrics(
        preds=preds,
        y_test=y_test.to_numpy(),
        y_train=y_train.to_numpy()
    )

    shape_metrics = compute_distribution_shape_metrics(preds=preds)
    
    df_forecast = pd.concat(
        [
            df_forecast.reset_index(drop=True),
            errors.reset_index(drop=True),
            ensemble_metrics.reset_index(drop=True),
            shape_metrics.reset_index(drop=True),
        ],
        axis=1,
    )

    df_samples = pd.DataFrame(preds.T)
    df_samples.columns = [f"sample_{i}" for i in range(preds.shape[0])]
    
    df_samples = pd.concat(
        [
            df_forecast[
                ["STUDY_ID", "species", "YEAR", "relative_YEAR", "model_name"]
            ].reset_index(drop=True),
            df_samples.reset_index(drop=True),
        ],
        axis=1,
    )

    return df_hist, df_forecast, df_samples