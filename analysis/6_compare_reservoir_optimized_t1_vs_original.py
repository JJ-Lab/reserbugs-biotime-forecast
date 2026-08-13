"""
Compare t+1 performance of the original reservoir model against a
series-specific optimized reservoir selected from the hyperparameter grid.

Goal
----
Using the 100-series evaluation subset, compare:

    1. Raw Type-M error
    2. Type-M skill relative to the mean baseline
    3. CRPS skill relative to the mean baseline

Optimization strategy
---------------------
The optimized reservoir is selected independently for each series.

For every series, the script evaluates all reservoir-grid configurations
available in:

    results/reservoir_grid_test_no_ndvi/
    forecast_reservoir_grid_test_no_ndvi.csv

and retains the configuration with the best t+1 performance according to
the metric specified by --select-metric (default: CRPS).

This produces an "oracle" benchmark representing the maximum performance
gain obtainable from the tested hyperparameter space when the optimal
configuration is known for each individual series.

Expected inputs
---------------
Original model outputs:

    results/reservoir/forecast_reservoir.csv

Mean baseline outputs:

    results/mean/forecast_mean.csv

Reservoir grid outputs:

    results/reservoir_grid_test_no_ndvi/
    forecast_reservoir_grid_test_no_ndvi.csv

Selected 100-series subset:

    data/reservoir_grid_test/selected_series_100.csv

Outputs
-------
The script only generates the t+1 boxplot figure:

    figures/reservoir_grid_t1_comparison/
    t1_boxplots.png
    t1_boxplots.pdf

Methodological note
-------------------
Because the optimal configuration is selected separately for each series
using observed t+1 forecast performance, results should be interpreted as
an upper-bound ("oracle") estimate of the improvement achievable through
reservoir hyperparameter tuning rather than as an unbiased estimate of
out-of-sample performance.

Run
---
    python compare_reservoir_optimized_t1_vs_original.py

Examples
--------
Use CRPS for configuration selection (default):

    python compare_reservoir_optimized_t1_vs_original.py \
        --select-metric CRPS

Use Type-M error for configuration selection:

    python compare_reservoir_optimized_t1_vs_original.py \
        --select-metric type_m_mean
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon


RESULTS_DIR = Path("results")
FIG_DIR = Path("figures/reservoir_grid_t1_comparison")

ORIGINAL_RESERVOIR_PATH = RESULTS_DIR / "reservoir" / "forecast_reservoir.csv"
MEAN_PATH = RESULTS_DIR / "mean" / "forecast_mean.csv"
GRID_FORECAST_PATH = RESULTS_DIR / "reservoir_grid_test_no_ndvi" / "forecast_reservoir_grid_test_no_ndvi.csv"
SELECTED_SERIES_PATH = Path("data/reservoir_grid_test/selected_series_100.csv")

PANEL_LABELS = ["A", "B", "C"]

HORIZON_COL = "relative_YEAR"
HORIZON = 1
MIN_VALID_PATHS = 0  # set to 400/500 if you want to exclude low-valid-path grid rows

METRICS_TO_PLOT = {
    "type_m_raw": "Raw Type-M error",
    "type_m_skill_vs_mean": "Type-M skill vs mean",
    "crps_skill_vs_mean": "CRPS skill vs mean",
}

MODEL_ORDER = ["Original", "Optimized"]


def add_series_id(df: pd.DataFrame) -> pd.DataFrame:
    name_col = "valid_name" if "valid_name" in df.columns else "species"
    required = ["STUDY_ID", name_col, "LATITUDE", "LONGITUDE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot build series_id. Missing columns: {missing}")

    out = df.copy()
    out["series_id"] = (
        out["STUDY_ID"].astype(str)
        + "__" + out[name_col].astype(str)
        + "__" + out["LATITUDE"].astype(str)
        + "__" + out["LONGITUDE"].astype(str)
    )
    return out


def load_selected_series_ids() -> set[str] | None:
    if not SELECTED_SERIES_PATH.exists():
        print(f"WARNING: selected-series file not found: {SELECTED_SERIES_PATH}. Using all overlapping series.")
        return None
    selected = pd.read_csv(SELECTED_SERIES_PATH)
    selected = add_series_id(selected)
    return set(selected["series_id"])


def load_t1_forecast(path: Path, model_label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing forecast file: {path}")
    df = pd.read_csv(path)
    df = add_series_id(df)

    if HORIZON_COL not in df.columns:
        raise ValueError(f"{path} does not contain '{HORIZON_COL}'.")

    df = df[df[HORIZON_COL] == HORIZON].copy()
    if df.empty:
        raise ValueError(f"No t+{HORIZON} rows found in {path}.")

    df["comparison_model"] = model_label
    return df


def select_best_grid_config_per_series(grid_t1: pd.DataFrame, select_metric: str = "CRPS") -> pd.DataFrame:
    group_cols = [
        "series_id",
        "reservoir_size",
        "n_lags",
        "spectral_radius",
        "leaking_rate",
    ]

    ranking = (
        grid_t1
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[select_metric])
        .groupby(group_cols, as_index=False)
        .agg(
            selected_metric_mean=(select_metric, "mean"),
            n_rows=(select_metric, "size"),
        )
        .sort_values(["series_id", "selected_metric_mean"])
    )

    best = ranking.groupby("series_id", as_index=False).first()
    return best
    
def select_best_grid_config_from_t1_forecast(
    grid_t1: pd.DataFrame,
    select_metric: str,
    reservoir_size: int | None,
    n_lags: int | None,
    spectral_radius: float | None,
    leaking_rate: float | None,
    min_valid_paths: int = 0,
) -> tuple[dict, pd.DataFrame]:
    """Select the best grid configuration using only t+1 forecast rows.

    Lower values are better for CRPS and type_m_mean. This function intentionally
    does not use the summary CSV, because that summary aggregates all forecast
    horizons.
    """
    if reservoir_size is not None or n_lags is not None or spectral_radius is not None or leaking_rate is not None:
        missing_args = {
            "reservoir_size": reservoir_size,
            "n_lags": n_lags,
            "spectral_radius": spectral_radius,
            "leaking_rate": leaking_rate,
        }
        missing = [k for k, v in missing_args.items() if v is None]
        if missing:
            raise ValueError(
                "To manually select a config you must provide all four grid parameters. "
                f"Missing: {missing}"
            )
        cfg = {
            "reservoir_size": reservoir_size,
            "n_lags": n_lags,
            "spectral_radius": spectral_radius,
            "leaking_rate": leaking_rate,
        }
        return cfg, pd.DataFrame()

    group_cols = ["reservoir_size", "n_lags", "spectral_radius", "leaking_rate"]
    missing_cols = [c for c in group_cols + [select_metric] if c not in grid_t1.columns]
    if missing_cols:
        raise ValueError(
            f"Grid forecast is missing required columns for selection: {missing_cols}.\n"
            f"Available columns: {grid_t1.columns.tolist()}"
        )

    selection_df = grid_t1.copy()
    selection_df = selection_df.replace([np.inf, -np.inf], np.nan)
    selection_df = selection_df.dropna(subset=[select_metric])

    if min_valid_paths > 0 and "n_valid_paths" in selection_df.columns:
        selection_df = selection_df[selection_df["n_valid_paths"] >= min_valid_paths].copy()

    if selection_df.empty:
        raise ValueError(
            f"No finite t+{HORIZON} rows available to select by '{select_metric}'."
        )

    agg_dict = {
        f"mean_{select_metric}_t1": (select_metric, "mean"),
        f"median_{select_metric}_t1": (select_metric, "median"),
        "n_forecast_rows_t1": (select_metric, "size"),
        "n_series_t1": ("series_id", "nunique"),
    }
    if "path_success_rate" in selection_df.columns:
        agg_dict["mean_path_success_rate_t1"] = ("path_success_rate", "mean")
    if "n_valid_paths" in selection_df.columns:
        agg_dict["mean_n_valid_paths_t1"] = ("n_valid_paths", "mean")

    ranked = (
        selection_df
        .groupby(group_cols, dropna=False)
        .agg(**agg_dict)
        .reset_index()
        .sort_values(f"mean_{select_metric}_t1", ascending=True)
    )

    best = ranked.iloc[0]
    cfg = {
        "reservoir_size": int(best["reservoir_size"]),
        "n_lags": int(best["n_lags"]),
        "spectral_radius": float(best["spectral_radius"]),
        "leaking_rate": float(best["leaking_rate"]),
    }
    return cfg, ranked


def filter_grid_config(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    for key, value in cfg.items():
        if key not in out.columns:
            raise ValueError(f"Grid forecast is missing config column: {key}")
        if isinstance(value, float):
            out = out[np.isclose(out[key].astype(float), value)]
        else:
            out = out[out[key] == value]
    return out.copy()


def prepare_metric_table(original: pd.DataFrame, optimized: pd.DataFrame, mean: pd.DataFrame) -> pd.DataFrame:
    required = ["type_m_mean", "CRPS"]
    for name, df in [("original", original), ("optimized", optimized), ("mean", mean)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{name} forecast is missing required columns: {missing}")

    orig_perf = original[["series_id", "comparison_model", "type_m_mean", "CRPS"]].copy()
    opt_perf = optimized[["series_id", "comparison_model", "type_m_mean", "CRPS"]].copy()
    model_perf = pd.concat([orig_perf, opt_perf], ignore_index=True)

    baseline = (
        mean[["series_id", "type_m_mean", "CRPS"]]
        .rename(columns={"type_m_mean": "type_m_mean_baseline", "CRPS": "CRPS_baseline"})
        .drop_duplicates(subset=["series_id"])
    )

    out = model_perf.merge(baseline, on="series_id", how="inner")

    out["type_m_raw"] = out["type_m_mean"]
    out["type_m_skill_vs_mean"] = 1 - out["type_m_mean"] / out["type_m_mean_baseline"]
    out["crps_skill_vs_mean"] = 1 - out["CRPS"] / out["CRPS_baseline"]

    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS_TO_PLOT:
        wide = df.pivot(index="series_id", columns="comparison_model", values=metric)
        wide = wide.dropna(subset=MODEL_ORDER)
        if len(wide) < 5:
            p = np.nan
        else:
            _, p = wilcoxon(wide["Optimized"], wide["Original"])

        diff = wide["Optimized"] - wide["Original"]
        rows.append({
            "metric": metric,
            "metric_label": METRICS_TO_PLOT[metric],
            "n_paired_series": len(wide),
            "median_original": wide["Original"].median(),
            "median_optimized": wide["Optimized"].median(),
            "median_difference_optimized_minus_original": diff.median(),
            "mean_original": wide["Original"].mean(),
            "mean_optimized": wide["Optimized"].mean(),
            "mean_difference_optimized_minus_original": diff.mean(),
            "wilcoxon_p_value": p,
        })
    return pd.DataFrame(rows)


def improvement_fractions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for metric in METRICS_TO_PLOT:
        wide = df.pivot(
            index="series_id",
            columns="comparison_model",
            values=metric
        ).dropna(subset=MODEL_ORDER)

        if metric == "type_m_raw":
            improved = wide["Optimized"] < wide["Original"]
            direction = "lower_is_better"
        else:
            improved = wide["Optimized"] > wide["Original"]
            direction = "higher_is_better"

        diff = wide["Optimized"] - wide["Original"]

        rows.append({
            "metric": metric,
            "metric_label": METRICS_TO_PLOT[metric],
            "direction": direction,
            "n_paired_series": len(wide),
            "n_improved": int(improved.sum()),
            "fraction_improved": float(improved.mean()),
            "percent_improved": 100 * float(improved.mean()),
            "median_difference_optimized_minus_original": float(diff.median()),
        })

    return pd.DataFrame(rows)


def make_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby("comparison_model"):
        row = {"comparison_model": model, "n_series": g["series_id"].nunique()}
        for metric in METRICS_TO_PLOT:
            row[f"mean_{metric}"] = g[metric].mean()
            row[f"median_{metric}"] = g[metric].median()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_boxplots(df: pd.DataFrame, out_dir: Path) -> None:
    plot_df = df.melt(
        id_vars=["series_id", "comparison_model"],
        value_vars=list(METRICS_TO_PLOT.keys()),
        var_name="metric",
        value_name="value",
    )
    plot_df["metric_label"] = plot_df["metric"].map(METRICS_TO_PLOT)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.8)

    g = sns.catplot(
        data=plot_df,
        x="comparison_model",
        y="value",
        col="metric_label",
        kind="box",
        order=MODEL_ORDER,
        sharey=False,
        height=5.8,
        aspect=0.95,
        showfliers=False,
    )

    panel_titles = [
        "Type M error",
        "Type M skill",
        "CRPS skill",
    ]

    for ax, letter, title in zip(
        g.axes.flat,
        PANEL_LABELS,
        panel_titles,
    ):
    
        ax.set_xlabel("")
        ax.set_ylabel("")
    
        ax.tick_params(axis="x", rotation=0, labelsize=22)
        ax.tick_params(axis="y", labelsize=22)
    
        if title != "Type M error":
            ax.axhline(0, color="black", linestyle="--", linewidth=1.5)
    
        ax.text(
            -0.18,
            1.10,
            letter,
            transform=ax.transAxes,
            fontsize=26,
            fontweight="bold",
            va="top",
            ha="left",
        )
    
        ax.set_title(
            title,
            fontsize=26,
            fontweight="bold",
            pad=18,
        )
    
    # g.set_titles("")
    g.fig.subplots_adjust(wspace=0.30, bottom=0.22, top=0.86)
    g.fig.tight_layout()
    g.fig.savefig(out_dir / "t1_boxplots.png", dpi=300, bbox_inches="tight")
    g.fig.savefig(out_dir / "t1_boxplots.pdf", bbox_inches="tight")
    plt.close(g.fig)


def plot_paired_lines(df: pd.DataFrame, metric: str, out_dir: Path) -> None:
    wide = df.pivot(index="series_id", columns="comparison_model", values=metric).dropna(subset=MODEL_ORDER)
    plot_df = wide.reset_index().melt(
        id_vars="series_id",
        value_vars=MODEL_ORDER,
        var_name="comparison_model",
        value_name="value",
    )

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, ax = plt.subplots(figsize=(5.8, 4.5))

    x_pos = {"Original": 0, "Optimized": 1}
    for sid, g in plot_df.groupby("series_id"):
        g = g.sort_values("comparison_model", key=lambda s: s.map(x_pos))
        ax.plot(
            [x_pos[m] for m in g["comparison_model"]],
            g["value"],
            alpha=0.22,
            linewidth=0.8,
        )

    sns.pointplot(
        data=plot_df,
        x="comparison_model",
        y="value",
        order=MODEL_ORDER,
        estimator="median",
        errorbar=("pi", 50),
        join=True,
        markers="D",
        color="black",
        ax=ax,
    )

    ax.set_title(METRICS_TO_PLOT[metric])
    ax.set_xlabel("")
    ax.set_ylabel(METRICS_TO_PLOT[metric])
    if "skill" in metric:
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / f"t1_paired_lines_{metric}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"t1_paired_lines_{metric}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-metric", default="CRPS", help="Column in t+1 grid forecast used to choose best config. Lower is better, e.g. CRPS or type_m_mean.")
    parser.add_argument("--reservoir-size", type=int, default=None)
    parser.add_argument("--n-lags", type=int, default=None)
    parser.add_argument("--spectral-radius", type=float, default=None)
    parser.add_argument("--leaking-rate", type=float, default=None)
    parser.add_argument("--min-valid-paths", type=int, default=MIN_VALID_PATHS)
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    selected_ids = load_selected_series_ids()

    original = load_t1_forecast(ORIGINAL_RESERVOIR_PATH, "Original")
    mean = load_t1_forecast(MEAN_PATH, "Mean baseline")
    grid = load_t1_forecast(GRID_FORECAST_PATH, "Optimized")

    # Select the optimized configuration using t+1 rows from the grid forecast,
    # not the all-horizon summary CSV.
    grid_for_selection = grid.copy()
    if selected_ids is not None:
        grid_for_selection = grid_for_selection[grid_for_selection["series_id"].isin(selected_ids)].copy()

    best_by_series = select_best_grid_config_per_series(
        grid_for_selection,
        select_metric=args.select_metric,
    )

    best_config_counts = (
        best_by_series
        .groupby(
            [
                "reservoir_size",
                "n_lags",
                "spectral_radius",
                "leaking_rate",
            ]
        )
        .size()
        .reset_index(name="n_series")
        .sort_values("n_series", ascending=False)
    )
    
    best_config_counts["percent"] = (
        100 * best_config_counts["n_series"]
        / best_config_counts["n_series"].sum()
    )
    
    print("\nTop 20 selected configurations:")
    print(best_config_counts.head(20))

    print("\n=== Hyperparameter frequencies among selected configurations ===")

    for param in [
        "reservoir_size",
        "n_lags",
        "spectral_radius",
        "leaking_rate",
    ]:
        print(f"\n{param}")
        print(
            best_by_series[param]
            .value_counts()
            .sort_index()
        )
    
    print(
        "\nSelected best optimized configuration per series "
        f"using t+1 {args.select_metric} from grid forecast."
    )
            
    optimized = grid.merge(
        best_by_series[
            [
                "series_id",
                "reservoir_size",
                "n_lags",
                "spectral_radius",
                "leaking_rate",
            ]
        ],
        on=[
            "series_id",
            "reservoir_size",
            "n_lags",
            "spectral_radius",
            "leaking_rate",
        ],
        how="inner",
    )

    if args.min_valid_paths > 0 and "n_valid_paths" in optimized.columns:
        optimized = optimized[optimized["n_valid_paths"] >= args.min_valid_paths].copy()

    if selected_ids is not None:
        original = original[original["series_id"].isin(selected_ids)].copy()
        mean = mean[mean["series_id"].isin(selected_ids)].copy()
        optimized = optimized[optimized["series_id"].isin(selected_ids)].copy()

    comparison = prepare_metric_table(original, optimized, mean)

    # Keep only series where both original and optimized are available.
    complete_series = (
        comparison.groupby("series_id")["comparison_model"]
        .nunique()
        .loc[lambda s: s == 2]
        .index
    )
    comparison = comparison[comparison["series_id"].isin(complete_series)].copy()

    print(
        f"Selected best optimized configuration per series "
        f"using t+{HORIZON} {args.select_metric} from grid forecast."
    )

    plot_boxplots(comparison, FIG_DIR)

    # summary = make_summary(comparison)
    # tests = paired_tests(comparison)
    improvement = improvement_fractions(comparison)
    
    # summary.to_csv(FIG_DIR / "t1_original_vs_optimized_summary.csv", index=False)
    # tests.to_csv(FIG_DIR / "t1_original_vs_optimized_paired_tests.csv", index=False)
    # improvement.to_csv(FIG_DIR / "t1_original_vs_optimized_fraction_improved.csv", index=False)
    
    print("\nFraction of series improved:")
    print(improvement.to_string(index=False))

    print("\nSeries used in paired comparison:", comparison["series_id"].nunique())
    print("Saved figure:", FIG_DIR / "t1_boxplots.png")
    print("Saved figure:", FIG_DIR / "t1_boxplots.pdf")


if __name__ == "__main__":
    main()
