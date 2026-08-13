"""
Analyze forecast availability / model convergence across time series.

This script quantifies which species-location time series have valid forecasts
for each model, computes the common intersection used for direct model
comparisons, and visualizes overlap among successfully forecasted series with
an UpSet-style plot.

Expected project layout
-----------------------
results/<model>/forecast_<model>.csv

data/forecast_clean.csv  (optional; used as the full valid-series universe when present)

Outputs
-------
figures/forecast_availability/model_success_summary.csv

Run
---
python analyze_forecast_availability.py

Examples
--------
Only analyse the five models that did not always converge:

python analyze_forecast_availability.py \
  --models ar1 auto_arima tweedie_glm_lag reservoir_biotic reservoir

Require all five forecast horizons:

python analyze_forecast_availability.py --required-horizons 5

Require at least 500 valid ensemble trajectories when n_valid_paths is present:

python analysis/analyze_forecast_availability.py --min-valid-paths 500
"""

from __future__ import annotations

import argparse
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_MODELS = [
    "mean",
    "persistence",
    "random_walk_drift",
    "ar1",
    "auto_arima",
    "random_forest",
    "tweedie_glm_lag",
    "reservoir_biotic",
    "reservoir",
]

MODEL_LABELS = {
    "mean": "Mean",
    "persistence": "Persistence",
    "random_walk_drift": "RW + drift",
    "ar1": "AR(1)",
    "auto_arima": "Auto-ARIMA",
    "random_forest": "Random forest",
    "tweedie_glm_lag": "Tweedie GLM",
    "reservoir_biotic": "Basic reservoir",
    "reservoir": "Full reservoir",
}

# Columns used to decide whether a forecast row is numerically usable.
# The script only checks columns that are present in the file.
DEFAULT_REQUIRED_NUMERIC_COLS = [
    "type_m_median",
    "CRPS",
    "dist_q50",
    "pred_q50",
    "dist_iqr",
]

EPS = 1e-12


def add_series_id(df: pd.DataFrame) -> pd.DataFrame:
    """Build the same species-location identifier used in the plotting scripts."""
    name_col = "valid_name" if "valid_name" in df.columns else "species"
    required = ["STUDY_ID", name_col, "LATITUDE", "LONGITUDE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot build series_id. Missing columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )

    out = df.copy()
    out["series_id"] = (
        out["STUDY_ID"].astype(str)
        + "__" + out[name_col].astype(str)
        + "__" + out["LATITUDE"].astype(str)
        + "__" + out["LONGITUDE"].astype(str)
    )
    return out


def load_universe(valid_series_file: Path) -> set[str] | None:
    """Load all valid input series if data/forecast_clean.csv is available."""
    if not valid_series_file.exists():
        print(f"WARNING: {valid_series_file} not found. Universe will be inferred from forecast files.")
        return None
    valid = add_series_id(pd.read_csv(valid_series_file))
    return set(valid["series_id"])


def detect_horizon_col(df: pd.DataFrame) -> str | None:
    for col in ["relative_YEAR", "forecast_horizon"]:
        if col in df.columns:
            return col
    return None


def load_model_forecast(
    model: str,
    results_dir: Path,
    required_horizons: int,
    min_valid_paths: int,
    required_numeric_cols: list[str],
) -> tuple[pd.DataFrame, set[str]]:
    """Return forecast table and set of series with valid complete forecasts."""
    path = results_dir / model / f"forecast_{model}.csv"
    if not path.exists():
        print(f"WARNING: missing forecast file for {model}: {path}")
        return pd.DataFrame(), set()

    df = add_series_id(pd.read_csv(path))
    df["model_name"] = model
    df["model_label"] = MODEL_LABELS.get(model, model)

    # Keep rows with finite values for metrics/summary columns that exist.
    check_cols = [c for c in required_numeric_cols if c in df.columns]
    if check_cols:
        for col in check_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        finite_mask = np.ones(len(df), dtype=bool)
        for col in check_cols:
            finite_mask &= np.isfinite(df[col].to_numpy(dtype=float))
        df = df[finite_mask].copy()

    # Optionally filter rows with too few valid ensemble trajectories.
    if min_valid_paths > 0 and "n_valid_paths" in df.columns:
        nvp = pd.to_numeric(df["n_valid_paths"], errors="coerce")
        df = df[nvp.isna() | (nvp >= min_valid_paths)].copy()

    # Decide whether a series is valid for this model.
    horizon_col = detect_horizon_col(df)
    if horizon_col is not None:
        # Count distinct horizons because duplicate rows can occur in some outputs.
        counts = df.groupby("series_id")[horizon_col].nunique()
    else:
        counts = df.groupby("series_id").size()

    valid_series = set(counts[counts >= required_horizons].index)
    return df, valid_series


def build_availability_table(model_to_series: dict[str, set[str]], universe: set[str]) -> pd.DataFrame:
    rows = []
    for sid in sorted(universe):
        row = {"series_id": sid}
        for model, ids in model_to_series.items():
            row[model] = sid in ids
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_model(model_to_series: dict[str, set[str]], universe: set[str]) -> pd.DataFrame:
    rows = []
    total = len(universe)
    for model, ids in model_to_series.items():
        n_valid = len(ids & universe)
        rows.append({
            "model_name": model,
            "model_label": MODEL_LABELS.get(model, model),
            "n_valid_series": n_valid,
            "n_missing_series": total - n_valid,
            "percent_valid": 100 * n_valid / total if total else np.nan,
        })
    return pd.DataFrame(rows).sort_values("n_valid_series", ascending=False)


def compute_pairwise_overlap(model_to_series: dict[str, set[str]], universe: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = list(model_to_series.keys())
    counts = pd.DataFrame(index=models, columns=models, dtype=float)
    jaccard = pd.DataFrame(index=models, columns=models, dtype=float)

    for a in models:
        A = model_to_series[a] & universe
        for b in models:
            B = model_to_series[b] & universe
            inter = len(A & B)
            union = len(A | B)
            counts.loc[a, b] = inter
            jaccard.loc[a, b] = inter / union if union else np.nan

    counts = counts.rename(index=MODEL_LABELS, columns=MODEL_LABELS)
    jaccard = jaccard.rename(index=MODEL_LABELS, columns=MODEL_LABELS)
    return counts, jaccard


def compute_upset_intersections(
    availability: pd.DataFrame,
    models: list[str],
    min_size: int = 1,
) -> pd.DataFrame:
    """Count exact intersections, i.e. each unique True/False model pattern."""
    grouped = (
        availability
        .groupby(models, dropna=False)
        .size()
        .reset_index(name="n_series")
    )
    grouped = grouped[grouped["n_series"] >= min_size].copy()
    grouped["n_models_valid"] = grouped[models].sum(axis=1)
    grouped["combination"] = grouped.apply(
        lambda r: " + ".join(MODEL_LABELS.get(m, m) for m in models if bool(r[m])) or "None",
        axis=1,
    )
    grouped = grouped.sort_values(["n_series", "n_models_valid"], ascending=[False, False])
    return grouped.reset_index(drop=True)


def plot_upset(
    intersections: pd.DataFrame,
    models: list[str],
    out_prefix: Path,
    max_intersections: int = 25,
) -> None:
    """Make a simple UpSet-style plot using only matplotlib."""
    plot_df = intersections.head(max_intersections).copy()
    if plot_df.empty:
        print("No intersections to plot.")
        return

    n = len(plot_df)
    x = np.arange(n)
    labels = [MODEL_LABELS.get(m, m) for m in models]

    fig = plt.figure(figsize=(max(8, 0.45 * n + 3), 5.8))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[3.0, 1.7], hspace=0.04)
    ax_bar = fig.add_subplot(gs[0])
    ax_mat = fig.add_subplot(gs[1], sharex=ax_bar)

    ax_bar.bar(x, plot_df["n_series"].to_numpy())
    ax_bar.set_ylabel("Number of time series")
    ax_bar.set_title("Overlap among successfully forecasted time series")
    ax_bar.tick_params(axis="x", labelbottom=False)

    # Add count labels to bars.
    ymax = plot_df["n_series"].max()
    for xi, val in zip(x, plot_df["n_series"]):
        ax_bar.text(xi, val + ymax * 0.015, str(int(val)), ha="center", va="bottom", fontsize=8, rotation=90)

    # Matrix of model membership.
    y_positions = np.arange(len(models))[::-1]
    ax_mat.set_yticks(y_positions)
    ax_mat.set_yticklabels(labels)
    ax_mat.set_ylim(-0.6, len(models) - 0.4)
    ax_mat.set_xlabel("Exact model combination")

    for i, (_, row) in enumerate(plot_df.iterrows()):
        active_y = []
        for j, model in enumerate(models):
            y = y_positions[j]
            is_active = bool(row[model])
            ax_mat.scatter(i, y, s=42 if is_active else 18, color="black" if is_active else "lightgray")
            if is_active:
                active_y.append(y)
        if len(active_y) > 1:
            ax_mat.plot([i, i], [min(active_y), max(active_y)], color="black", linewidth=1.2)

    ax_mat.set_xticks(x)
    ax_mat.set_xticklabels([""] * n)
    ax_mat.spines[["top", "right"]].set_visible(False)
    ax_bar.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_jaccard_heatmap(jaccard: pd.DataFrame, out_prefix: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(jaccard.to_numpy(dtype=float), vmin=0, vmax=1)
    ax.set_xticks(np.arange(jaccard.shape[1]))
    ax.set_yticks(np.arange(jaccard.shape[0]))
    ax.set_xticklabels(jaccard.columns, rotation=45, ha="right")
    ax.set_yticklabels(jaccard.index)
    ax.set_title("Pairwise overlap in valid forecast sets")

    for i in range(jaccard.shape[0]):
        for j in range(jaccard.shape[1]):
            val = jaccard.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Jaccard similarity")
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze overlap among time series with valid forecasts by model.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--valid-series-file", type=Path, default=Path("data/forecast_clean.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures/forecast_availability"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--required-horizons", type=int, default=5)
    parser.add_argument("--min-valid-paths", type=int, default=0)
    parser.add_argument("--min-intersection-size", type=int, default=1)
    parser.add_argument("--max-intersections", type=int, default=25)
    parser.add_argument(
        "--required-numeric-cols",
        nargs="+",
        default=DEFAULT_REQUIRED_NUMERIC_COLS,
        help="Forecast columns checked for finite values if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_to_series: dict[str, set[str]] = {}
    all_forecast_ids: set[str] = set()

    for model in args.models:
        _, valid_ids = load_model_forecast(
            model=model,
            results_dir=args.results_dir,
            required_horizons=args.required_horizons,
            min_valid_paths=args.min_valid_paths,
            required_numeric_cols=args.required_numeric_cols,
        )
        model_to_series[model] = valid_ids
        all_forecast_ids |= valid_ids

    universe = load_universe(args.valid_series_file)
    if universe is None:
        universe = all_forecast_ids

    # Keep only series that are in the input universe.
    model_to_series = {m: ids & universe for m, ids in model_to_series.items()}

    availability = build_availability_table(model_to_series, universe)
    model_summary = summarize_by_model(model_to_series, universe)
    common_ids = set.intersection(*(ids for ids in model_to_series.values())) if model_to_series else set()

    intersections = compute_upset_intersections(
        availability=availability,
        models=list(model_to_series.keys()),
        min_size=args.min_intersection_size,
    )
    counts, jaccard = compute_pairwise_overlap(model_to_series, universe)

    # Save tables.
    # availability.to_csv(args.out_dir / "per_series_forecast_availability.csv", index=False)
    # model_summary.to_csv(args.out_dir / "model_success_summary.csv", index=False)
    # intersections.to_csv(args.out_dir / "upset_intersections.csv", index=False)
    # counts.to_csv(args.out_dir / "pairwise_overlap_counts.csv")
    # jaccard.to_csv(args.out_dir / "pairwise_jaccard.csv")

    # Save common-series IDs separately for reuse in other scripts if desired.
    pd.DataFrame({"series_id": sorted(common_ids)}).to_csv(args.out_dir / "common_series_all_models.csv", index=False)

    # Make plots.
    plot_upset(
        intersections=intersections,
        models=list(model_to_series.keys()),
        out_prefix=args.out_dir / "upset_forecast_availability",
        max_intersections=args.max_intersections,
    )
    plot_jaccard_heatmap(jaccard, args.out_dir / "pairwise_jaccard_heatmap")

    # Console summary.
    print("\n=== Forecast availability summary ===")
    print(f"Universe size: {len(universe)} time series")
    print(model_summary.to_string(index=False))
    print(f"\nCommon intersection across all selected models: {len(common_ids)} time series")
    print("\nLargest exact intersections:")
    print(intersections[["combination", "n_series"]].head(15).to_string(index=False))
    print(f"\nOutputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
