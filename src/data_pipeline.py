import pandas as pd


def clean_columns(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df


def standardize_biotime_columns(df):
    df = clean_columns(df)

    rename_map = {
        "year": "YEAR",
        "latitude": "LATITUDE",
        "longitude": "LONGITUDE",
        "abundance": "ABUNDANCE",
        "study_id": "STUDY_ID",
    }

    df = df.rename(columns={
        old: new for old, new in rename_map.items()
        if old in df.columns and new not in df.columns
    })

    return df


def validate_columns(df, required, dataset_name):
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}\n"
            f"Available columns are: {df.columns.tolist()}"
        )


def aggregate_monthly_to_annual(df):
    df = clean_columns(df)

    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df["year"] = df["valid_time"].dt.year

    df["tp"] = df["tp"] * df["valid_time"].dt.days_in_month

    sum_vars = ["tp"]
    ignore_vars = ["valid_time", "year", "latitude", "longitude", "site_id"]

    mean_vars = [
        col for col in df.select_dtypes("number").columns
        if col not in sum_vars + ignore_vars
    ]

    agg_dict = {var: "mean" for var in mean_vars}
    agg_dict.update({var: "sum" for var in sum_vars})

    return (
        df.groupby(["site_id", "year", "latitude", "longitude"], as_index=False)
        .agg(agg_dict)
    )


def has_consecutive_years(years, min_len=10):
    years = sorted(pd.Series(years).dropna().astype(int).unique())

    if len(years) == 0:
        return False

    streak = 1
    max_streak = 1

    for i in range(1, len(years)):
        if years[i] == years[i - 1] + 1:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 1

    return max_streak >= min_len


def filter_series_complete_consecutive_years(
    df,
    min_years=10,
    required_cols=None,
):
    if required_cols is None:
        required_cols = [
            "ABUNDANCE",
            "tp",
            "u10",
            "v10",
            "t2m",
            "lai_hv",
            "lai_lv",
        ]

    df = df.copy()
    df_complete = df.dropna(subset=required_cols)

    group_cols = [
        "STUDY_ID",
        "valid_name",
        "LATITUDE",
        "LONGITUDE",
    ]

    valid = (
        df_complete
        .groupby(group_cols)["YEAR"]
        .apply(lambda x: has_consecutive_years(x, min_len=min_years))
        .reset_index(name="valid_series")
    )

    valid = valid[valid["valid_series"]]

    print("Series before filter:", df.groupby(group_cols).ngroups)
    print("Series after filter:", len(valid))

    return df_complete.merge(
        valid[group_cols],
        on=group_cols,
        how="inner",
    )


def add_series_id(df):
    name_col = "valid_name" if "valid_name" in df.columns else "species"

    df = df.copy()
    df["series_id"] = (
        df["STUDY_ID"].astype(str)
        + "__" + df[name_col].astype(str)
        + "__" + df["LATITUDE"].astype(str)
        + "__" + df["LONGITUDE"].astype(str)
    )
    return df


def filter_by_forecast_clean(
    df,
    historical_clean_path="data/forecast_clean.csv",
):
    valid = pd.read_csv(historical_clean_path)

    df = add_series_id(df)
    valid = add_series_id(valid)

    valid_ids = set(valid["series_id"])

    print("Series before forecast_clean filter:", df["series_id"].nunique())

    df = df[df["series_id"].isin(valid_ids)].copy()

    print("Series in forecast_clean:", len(valid_ids))
    print("Series after forecast_clean filter:", df["series_id"].nunique())

    return df.drop(columns=["series_id"])

def generate_merged_data(
    biotime_path,
    climate_path,
    output_path=None,
):
    df_biotime = pd.read_csv(biotime_path)
    df_climate = pd.read_csv(climate_path)

    df_biotime = standardize_biotime_columns(df_biotime)
    df_climate = clean_columns(df_climate)

    required_biotime = [
        "YEAR",
        "LATITUDE",
        "LONGITUDE",
        "STUDY_ID",
        "valid_name",
        "ABUNDANCE",
    ]

    required_climate = [
        "valid_time",
        "latitude",
        "longitude",
        "tp",
        "u10",
        "v10",
        "t2m",
        "lai_hv",
        "lai_lv",
        "site_id",
    ]

    validate_columns(df_biotime, required_biotime, "BioTIME data")
    validate_columns(df_climate, required_climate, "Climate data")

    df_annual = aggregate_monthly_to_annual(df_climate)

    df_merged = df_biotime.merge(
        df_annual,
        left_on=["YEAR", "LATITUDE", "LONGITUDE"],
        right_on=["year", "latitude", "longitude"],
        how="left",
    )

    features = [
        "STUDY_ID",
        "valid_name",
        "YEAR",
        "ABUNDANCE",
        "tp",
        "u10",
        "v10",
        "t2m",
        "lai_hv",
        "lai_lv",
        "LATITUDE",
        "LONGITUDE",
    ]

    validate_columns(df_merged, features, "Merged data")

    merged_data = df_merged[features].copy()

    n_missing_climate = (
        merged_data[["tp", "u10", "v10", "t2m", "lai_hv", "lai_lv"]]
        .isna()
        .any(axis=1)
        .sum()
    )

    print(f"Rows in merged_data: {len(merged_data)}")
    print(f"Rows with missing climate data: {n_missing_climate}")

    if output_path is not None:
        merged_data.to_csv(output_path, index=False)

    return merged_data