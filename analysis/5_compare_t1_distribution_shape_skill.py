"""
Compare distribution-shape metrics between series with positive vs negative
CRPS Skill Score at the first forecast horizon (t+1).

Main comparison:
    Group A: target model better than AR(1) at t+1
             CRPS skill = 1 - CRPS_target / CRPS_ar1 > 0

    Group B: target model worse than AR(1) at t+1
             CRPS skill = 1 - CRPS_target / CRPS_ar1 < 0

This version is focused on interpretable distribution-shape hypotheses:
uncertainty, tails, asymmetry, entropy/complexity and multimodality.
It also keeps a full optional scan of all dist_* features.

"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.tsa.stattools import acf

try:
    from statsmodels.stats.multitest import multipletests
except Exception:  # pragma: no cover
    multipletests = None


RESULTS_DIR = "results"
FIG_DIR = "figures"
VALID_SERIES_FILE = os.path.join("data", "forecast_clean.csv")

TARGET_MODEL = "reservoir"
REFERENCE_MODEL = "ar1"
METRIC = "CRPS"

HORIZON = 1
HORIZON_COL = "relative_YEAR"
MIN_VALID_PATHS = 500
USE_VALID_SERIES_FILTER = True

# Main interpretation should use a small set of non-redundant hypotheses.
# The script can still scan all dist_* variables for discovery.
RUN_FULL_DIST_SCAN = True

# If True, include path diagnostics. Keep False for strict distribution-shape-only analysis.
INCLUDE_PATH_DIAGNOSTICS = False
PATH_DIAGNOSTIC_COLS = [
    "n_valid_paths",
    "n_diverged_paths",
    "path_success_rate",
]

# Raw quantiles mostly measure level and can dominate the ranking. They are excluded
# from the focused interpretation but still available in the full scan if RUN_FULL_DIST_SCAN=True.
FOCUSED_FEATURES = [
    # global uncertainty / width
    "dist_std",
    "dist_cv",
    "dist_iqr",
    "dist_pi90",
    "dist_pi98",

    # relative tail weight
    "dist_pi90_pi50",
    "dist_pi98_pi50",
    "dist_kurtosis_excess",
    "dist_outlier_rate_iqr",

    # asymmetry
    "dist_skew",
    "dist_quantile_skew",

    # entropy / concentration
    "dist_hist_entropy_norm",
    "dist_kde_entropy",

    # multimodality / normality proxy
    "dist_n_modes_kde",
    "dist_normaltest_p",

    # robust concentration
    "dist_mad_std_ratio",
]

TRAIN_FEATURES = [
    "mean_abundance",
    "variance",
    "cv",
    "acf1",
    "entropy",
    "n_train_years",
]

INDEX_DEFINITIONS = {
    "uncertainty_index": ["dist_std", "dist_cv", "dist_pi90", "dist_pi98"],
    "tail_index": ["dist_pi98_pi50", "dist_kurtosis_excess", "dist_outlier_rate_iqr"],
    "asymmetry_index": ["dist_skew", "dist_quantile_skew"],
    "complexity_index": ["dist_hist_entropy_norm", "dist_kde_entropy"],
}


def add_series_id(df):
    name_col = "valid_name" if "valid_name" in df.columns else "species"
    required = ["STUDY_ID", name_col, "LATITUDE", "LONGITUDE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot build series_id. Missing columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.copy()
    df["series_id"] = (
        df["STUDY_ID"].astype(str)
        + "__" + df[name_col].astype(str)
        + "__" + df["LATITUDE"].astype(str)
        + "__" + df["LONGITUDE"].astype(str)
    )
    return df


def load_model_forecast(model):
    path = os.path.join(RESULTS_DIR, model, f"forecast_{model}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Forecast file not found: {path}")
    df = pd.read_csv(path)
    df["model_name"] = model
    return add_series_id(df)


def load_valid_series_ids():
    if not os.path.exists(VALID_SERIES_FILE):
        warnings.warn(
            f"Valid-series file not found: {VALID_SERIES_FILE}. Continuing without this filter."
        )
        return None
    valid = pd.read_csv(VALID_SERIES_FILE)
    valid = add_series_id(valid)
    return set(valid["series_id"])


def filter_min_valid_paths(df, min_valid_paths=500):
    if "n_valid_paths" not in df.columns:
        return df.copy()
    has_path_diag = df["n_valid_paths"].notna()
    valid_rows = (~has_path_diag) | (df["n_valid_paths"] >= min_valid_paths)
    return df[valid_rows].copy()


def filter_horizon(df, horizon=1, horizon_col="relative_YEAR"):
    if horizon_col not in df.columns:
        raise ValueError(
            f"Horizon column '{horizon_col}' not found. Available columns: {df.columns.tolist()}"
        )
    out = df[df[horizon_col] == horizon].copy()
    if out.empty:
        raise ValueError(
            f"No rows found for {horizon_col} == {horizon}. "
            "Check how forecast horizons are encoded in the forecast files."
        )
    return out


def available_numeric_features(df, candidates):
    return [
        c for c in candidates
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]


def select_full_shape_features(df):
    features = [c for c in df.columns if c.startswith("dist_")]
    if INCLUDE_PATH_DIAGNOSTICS:
        features += [c for c in PATH_DIAGNOSTIC_COLS if c in df.columns]
    features = available_numeric_features(df, features)
    if not features:
        raise ValueError("No numeric distribution-shape features found.")
    return features


def robust_zscore(s):
    """Median/MAD z-score, safer for heavy-tailed shape metrics."""
    s = pd.Series(s, dtype=float)
    med = s.median(skipna=True)
    mad = np.nanmedian(np.abs(s - med))
    if not np.isfinite(mad) or mad == 0:
        sd = s.std(skipna=True)
        if not np.isfinite(sd) or sd == 0:
            return pd.Series(np.nan, index=s.index)
        return (s - s.mean(skipna=True)) / sd
    return 0.6745 * (s - med) / mad


def add_interpretable_indices(df):
    df = df.copy()
    created = []

    for index_name, cols in INDEX_DEFINITIONS.items():
        cols = available_numeric_features(df, cols)
        if len(cols) < 2:
            continue
        z = pd.concat([robust_zscore(df[c]) for c in cols], axis=1)
        df[index_name] = z.mean(axis=1, skipna=True)
        created.append(index_name)

    # A transparent single-variable alias that is easy to discuss.
    if "dist_n_modes_kde" in df.columns:
        df["multimodality_index"] = df["dist_n_modes_kde"]
        created.append("multimodality_index")

    return df, created

def sample_entropy(x, m=2, r=None):
    """
    Simple sample entropy implementation.
    Higher values = more irregular series.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < m + 2:
        return np.nan

    if r is None:
        r = 0.2 * np.std(x)

    if r == 0:
        return 0.0

    def _phi(mm):
        patterns = np.array([
            x[i:i + mm]
            for i in range(len(x) - mm + 1)
        ])

        count = 0
        total = 0

        for i in range(len(patterns)):
            dist = np.max(np.abs(patterns - patterns[i]), axis=1)
            matches = np.sum(dist <= r) - 1
            count += matches
            total += len(patterns) - 1

        return count / total if total > 0 else np.nan

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)

    if phi_m <= 0 or phi_m1 <= 0:
        return np.nan

    return -np.log(phi_m1 / phi_m)

def compute_series_features(hist_df):
    rows = []

    for sid, g in hist_df.groupby("series_id"):
        g = g.sort_values("YEAR")
        y = g["ABUNDANCE"].astype(float).to_numpy()
        y = y[np.isfinite(y)]

        if len(y) < 3:
            continue

        mean_y = np.mean(y)
        sd_y = np.std(y, ddof=1)

        try:
            acf1 = acf(y, nlags=1, fft=False)[1]
        except Exception:
            acf1 = np.nan

        rows.append({
            "series_id": sid,
            "n_train_years": len(y),
            "mean_abundance": mean_y,
            "variance": np.var(y, ddof=1),
            "cv": sd_y / mean_y if mean_y != 0 else np.nan,
            "acf1": acf1,
            "entropy": sample_entropy(y),
            "min_abundance": np.min(y),
            "max_abundance": np.max(y),
        })

    return pd.DataFrame(rows)

def load_model_history(model):
    path = os.path.join(
        RESULTS_DIR,
        model,
        f"historical_{model}.csv"
    )

    df = pd.read_csv(path)
    df["model_name"] = model

    return add_series_id(df)

def cliffs_delta(x, y):
    """Positive means x tends to be larger than y. x = skill-positive group."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan

    n_greater = 0
    n_less = 0
    for xi in x:
        n_greater += np.sum(xi > y)
        n_less += np.sum(xi < y)
    return (n_greater - n_less) / (len(x) * len(y))


def cliffs_delta_magnitude(delta):
    if not np.isfinite(delta):
        return "NA"
    ad = abs(delta)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def safe_ratio(numerator, denominator):
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return numerator / denominator


def bh_fdr(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    mask = np.isfinite(p)
    if mask.sum() == 0:
        return out
    if multipletests is not None:
        out[mask] = multipletests(p[mask], method="fdr_bh")[1]
        return out

    ranked_idx = np.argsort(p[mask])
    p_sorted = p[mask][ranked_idx]
    m = len(p_sorted)
    adjusted_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        running_min = min(running_min, p_sorted[i] * m / rank)
        adjusted_sorted[i] = running_min
    adjusted = np.empty(m, dtype=float)
    adjusted[ranked_idx] = np.minimum(adjusted_sorted, 1.0)
    out[mask] = adjusted
    return out


def build_t1_analysis_table():
    valid_ids = load_valid_series_ids() if USE_VALID_SERIES_FILTER else None

    target = load_model_forecast(TARGET_MODEL)
    reference = load_model_forecast(REFERENCE_MODEL)
    df = pd.concat([target, reference], ignore_index=True)

    if valid_ids is not None:
        df = df[df["series_id"].isin(valid_ids)].copy()

    df = filter_min_valid_paths(df, min_valid_paths=MIN_VALID_PATHS)
    df = filter_horizon(df, horizon=HORIZON, horizon_col=HORIZON_COL)

    if METRIC not in df.columns:
        raise ValueError(f"Metric column '{METRIC}' not found. Available columns: {df.columns.tolist()}")

    perf = df.groupby(["model_name", "series_id"], as_index=False)[METRIC].mean()
    wide = perf.pivot(index="series_id", columns="model_name", values=METRIC).dropna(
        subset=[TARGET_MODEL, REFERENCE_MODEL]
    )

    skill_col = f"{TARGET_MODEL}_skill_vs_{REFERENCE_MODEL}_t{HORIZON}"
    wide[skill_col] = 1 - wide[TARGET_MODEL] / wide[REFERENCE_MODEL]

    target_t1 = df[df["model_name"] == TARGET_MODEL].copy()
    full_features = select_full_shape_features(target_t1)
    focused_features = available_numeric_features(target_t1, FOCUSED_FEATURES)

    id_cols = [
        "series_id", "STUDY_ID", "species" if "species" in target_t1.columns else "valid_name",
        "LATITUDE", "LONGITUDE", "YEAR", HORIZON_COL,
    ]
    id_cols = [c for c in id_cols if c in target_t1.columns]

    shape = target_t1[id_cols + full_features].copy()
    shape = shape.drop_duplicates(subset=["series_id"])

    out = shape.merge(
        wide[[TARGET_MODEL, REFERENCE_MODEL, skill_col]],
        left_on="series_id",
        right_index=True,
        how="inner",
    )

    out["skill_group"] = np.select(
        [out[skill_col] > 0, out[skill_col] < 0],
        [f"{TARGET_MODEL}_better", f"{TARGET_MODEL}_worse"],
        default="tie",
    )
    out[f"{TARGET_MODEL}_worse_than_{REFERENCE_MODEL}_t{HORIZON}"] = out[skill_col] < 0

    out, index_features = add_interpretable_indices(out)
    focused_features = focused_features + index_features

    return out, full_features, focused_features, skill_col


def compare_groups(df, features):
    good_label = f"{TARGET_MODEL}_better"
    bad_label = f"{TARGET_MODEL}_worse"
    results = []

    for feature in features:
        good = df.loc[df["skill_group"] == good_label, feature].dropna()
        bad = df.loc[df["skill_group"] == bad_label, feature].dropna()

        if len(good) < 5 or len(bad) < 5:
            p_value = np.nan
            delta = np.nan
        else:
            _, p_value = mannwhitneyu(good, bad, alternative="two-sided")
            delta = cliffs_delta(good, bad)

        median_good = good.median() if len(good) else np.nan
        median_bad = bad.median() if len(bad) else np.nan
        mean_good = good.mean() if len(good) else np.nan
        mean_bad = bad.mean() if len(bad) else np.nan

        results.append({
            "feature": feature,
            f"n_{good_label}": len(good),
            f"n_{bad_label}": len(bad),
            f"median_{good_label}": median_good,
            f"median_{bad_label}": median_bad,
            "median_difference_good_minus_bad": median_good - median_bad,
            "median_ratio_bad_over_good": safe_ratio(median_bad, median_good),
            "median_ratio_good_over_bad": safe_ratio(median_good, median_bad),
            f"mean_{good_label}": mean_good,
            f"mean_{bad_label}": mean_bad,
            "mean_difference_good_minus_bad": mean_good - mean_bad,
            "mean_ratio_bad_over_good": safe_ratio(mean_bad, mean_good),
            "mannwhitney_p_value": p_value,
            "fdr_bh_p_value": np.nan,
            "cliffs_delta_good_vs_bad": delta,
            "effect_magnitude": cliffs_delta_magnitude(delta),
            "larger_in_group": (
                good_label if np.isfinite(delta) and delta > 0
                else bad_label if np.isfinite(delta) and delta < 0
                else "NA"
            ),
        })

    results_df = pd.DataFrame(results)
    results_df["fdr_bh_p_value"] = bh_fdr(results_df["mannwhitney_p_value"])
    results_df["abs_cliffs_delta"] = results_df["cliffs_delta_good_vs_bad"].abs()
    return results_df.sort_values(
        ["fdr_bh_p_value", "abs_cliffs_delta"],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)


def print_table(title, df, n=20):
    print(f"\n{title}")
    cols = [
        "feature",
        "median_reservoir_better",
        "median_reservoir_worse",
        "median_ratio_bad_over_good",
        "mannwhitney_p_value",
        "fdr_bh_p_value",
        "cliffs_delta_good_vs_bad",
        "effect_magnitude",
        "larger_in_group",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df.head(n)[cols].to_string(index=False))


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    analysis_df, full_features, focused_features, skill_col = build_t1_analysis_table()

    hist = load_model_history(TARGET_MODEL)

    train_features = compute_series_features(hist)

    analysis_df = analysis_df.merge(
        train_features,
        on="series_id",
        how="left"
    )

    focused_tests_df = compare_groups(analysis_df, focused_features)
    train_tests = compare_groups(analysis_df, TRAIN_FEATURES)
    train_tests = train_tests.sort_values("abs_cliffs_delta", ascending=False)
    
    if RUN_FULL_DIST_SCAN:
        tests_df = compare_groups(analysis_df, full_features)
    else:
        tests_df = focused_tests_df.copy()

    # base_name = f"{TARGET_MODEL}_t{HORIZON}_distribution_shape_vs_{REFERENCE_MODEL}"
    # analysis_path = os.path.join(FIG_DIR, f"{base_name}.csv")
    # tests_path = os.path.join(FIG_DIR, f"{base_name}_tests.csv")
    # top_path = os.path.join(FIG_DIR, f"{base_name}_top_effects.csv")
    # focused_path = os.path.join(FIG_DIR, f"{base_name}_focused_tests.csv")

    # train_tests_path = os.path.join(FIG_DIR, f"{TARGET_MODEL}_training_features_vs_skill.csv")

    # analysis_df.to_csv(analysis_path, index=False)
    # tests_df.to_csv(tests_path, index=False)
    # focused_tests_df.to_csv(focused_path, index=False)

    # train_tests.to_csv(train_tests_path, index=False)

    top = tests_df.sort_values("abs_cliffs_delta", ascending=False, na_position="last").head(15)
    # top.to_csv(top_path, index=False)

    n_total = analysis_df["series_id"].nunique()
    n_good = (analysis_df["skill_group"] == f"{TARGET_MODEL}_better").sum()
    n_bad = (analysis_df["skill_group"] == f"{TARGET_MODEL}_worse").sum()
    n_tie = (analysis_df["skill_group"] == "tie").sum()

    print(f"Target model: {TARGET_MODEL}")
    print(f"Reference model: {REFERENCE_MODEL}")
    print(f"Metric: {METRIC}")
    print(f"Horizon: {HORIZON_COL} == {HORIZON}")
    print(f"Skill column: {skill_col}")
    print(f"Full distribution-shape features scanned: {len(full_features)}")
    print(f"Focused features and indices tested: {len(focused_features)}")
    print(f"Total series analysed: {n_total}")
    print(f"Series with positive skill: {n_good}")
    print(f"Series with negative skill: {n_bad}")
    print(f"Series with zero skill: {n_tie}")

    print_table("Focused hypothesis tests:", focused_tests_df, n=30)
    print_table("Training-series feature tests:", train_tests, n=30)
    print_table("Top full-scan effects by |Cliff's delta|:", top, n=15)

    # print("\nSaved:")
    # print(analysis_path)
    # print(tests_path)
    # print(top_path)
    # print(focused_path)
    # print(train_tests_path)


if __name__ == "__main__":
    main()
