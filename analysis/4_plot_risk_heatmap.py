"""
Plot a single reliability-risk heatmap for reservoir forecasts.

The script computes everything from scratch using this project layout:

    results/<target_model>/forecast_<target_model>.csv
    results/<reference_model>/forecast_<reference_model>.csv
    results/<target_model>/historical_<target_model>.csv
    data/forecast_clean.csv        optional valid-series filter

Heatmap definition
------------------
X axis:
    abs(forecast median - last training value) / historical training std

Y axis:
    forecast IQR / historical IQR

Colour:
    observed risk within each 2D bin:
    P(CRPS_target > CRPS_reference * (1 + bad_margin))

Example
-------
    python plot_single_reliability_risk_heatmap.py \
        --target-model reservoir \
        --reference-model ar1 \
        --horizon 1 \
        --bad-margin 0.05
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr



RESULTS_DIR = Path("results")
VALID_SERIES_FILE = Path("data/forecast_clean.csv")
DEFAULT_OUT_DIR = Path("figures/single_risk_heatmap_t1")

HORIZON_COL = "relative_YEAR"
CRPS_COL = "CRPS"
EPS = 1e-12

X_COL = "abs_forecast_median_shift_from_last_over_historical_std"
Y_COL = "forecast_iqr_over_historical_iqr"

AXIS_LABEL_SIZE = 20
TICK_SIZE = 18
CBAR_LABEL_SIZE = 20
CBAR_TICK_SIZE = 18

def add_series_id(df: pd.DataFrame) -> pd.DataFrame:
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


def load_valid_series_ids(use_filter: bool) -> set[str] | None:
    if not use_filter:
        return None
    if not VALID_SERIES_FILE.exists():
        print(f"WARNING: {VALID_SERIES_FILE} not found. Continuing without valid-series filter.")
        return None
    valid = add_series_id(pd.read_csv(VALID_SERIES_FILE))
    return set(valid["series_id"])


def load_forecast(model: str, horizon: int) -> pd.DataFrame:
    path = RESULTS_DIR / model / f"forecast_{model}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Forecast file not found: {path}")

    df = add_series_id(pd.read_csv(path))

    if HORIZON_COL not in df.columns:
        raise ValueError(f"{path} does not contain {HORIZON_COL!r}.")
    if CRPS_COL not in df.columns:
        raise ValueError(f"{path} does not contain {CRPS_COL!r}.")

    df = df[df[HORIZON_COL] == horizon].copy()
    if df.empty:
        raise ValueError(f"No t+{horizon} rows found in {path}.")

    return df


def load_training_features(model: str) -> pd.DataFrame:
    path = RESULTS_DIR / model / f"historical_{model}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Historical file not found: {path}")

    hist = add_series_id(pd.read_csv(path))
    required = ["YEAR", "ABUNDANCE"]
    missing = [c for c in required if c not in hist.columns]
    if missing:
        raise ValueError(f"Historical file {path} is missing columns: {missing}.")

    rows = []
    for sid, g in hist.sort_values("YEAR").groupby("series_id"):
        y = pd.to_numeric(g["ABUNDANCE"], errors="coerce").dropna()
        if len(y) == 0:
            last = std = q25 = q75 = iqr = np.nan
            n = int(g["YEAR"].nunique())
        else:
            last = float(y.iloc[-1])
            std = float(y.std(ddof=1)) if len(y) > 1 else np.nan
            q25 = float(y.quantile(0.25))
            q75 = float(y.quantile(0.75))
            iqr = q75 - q25
            n = int(g["YEAR"].nunique())

        rows.append({
            "series_id": sid,
            "n_train_years": n,
            "historical_last_value": last,
            "historical_std": std,
            "historical_iqr": iqr,
        })

    return pd.DataFrame(rows)


def choose_forecast_median_column(df: pd.DataFrame, preferred: str | None = None) -> str:
    candidates = []
    if preferred:
        candidates.append(preferred)
    candidates.extend(["pred_q50", "dist_q50"])

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        "Could not find a forecast median column. Expected one of "
        f"{candidates}. Available columns: {df.columns.tolist()}"
    )


def build_analysis_table(args: argparse.Namespace) -> pd.DataFrame:
    valid_ids = load_valid_series_ids(not args.no_valid_series_filter)

    target = load_forecast(args.target_model, args.horizon)
    reference = load_forecast(args.reference_model, args.horizon)

    if valid_ids is not None:
        target = target[target["series_id"].isin(valid_ids)].copy()
        reference = reference[reference["series_id"].isin(valid_ids)].copy()

    if args.min_valid_paths > 0 and "n_valid_paths" in target.columns:
        target = target[
            target["n_valid_paths"].isna()
            | (target["n_valid_paths"] >= args.min_valid_paths)
        ].copy()

    median_col = choose_forecast_median_column(target, args.median_col)

    required_target_cols = ["series_id", CRPS_COL, median_col]
    if "dist_iqr" not in target.columns:
        raise ValueError("Target forecast file must contain 'dist_iqr' to compute forecast IQR / historical IQR.")
    required_target_cols.append("dist_iqr")

    optional_cols = [
        "STUDY_ID", "species", "valid_name", "LATITUDE", "LONGITUDE",
        "YEAR", HORIZON_COL, "n_valid_paths"
    ]
    target_cols = list(dict.fromkeys([c for c in optional_cols + required_target_cols if c in target.columns]))

    target_small = target[target_cols].drop_duplicates("series_id").rename(
        columns={
            CRPS_COL: f"CRPS_{args.target_model}",
            median_col: "forecast_median",
        }
    )

    reference_small = reference[["series_id", CRPS_COL]].drop_duplicates("series_id").rename(
        columns={CRPS_COL: f"CRPS_{args.reference_model}"}
    )

    out = (
        target_small
        .merge(reference_small, on="series_id", how="inner")
        .merge(load_training_features(args.target_model), on="series_id", how="left")
    )

    hist_std = out["historical_std"].where(out["historical_std"] > 0, np.nan)
    hist_iqr = out["historical_iqr"].where(out["historical_iqr"] > 0, np.nan)

    out[X_COL] = (out["forecast_median"] - out["historical_last_value"]).abs() / hist_std
    out[Y_COL] = out["dist_iqr"] / hist_iqr

    out["crps_ratio_vs_reference"] = (
        out[f"CRPS_{args.target_model}"] / out[f"CRPS_{args.reference_model}"]
    )
    out["log10_crps_ratio_vs_reference"] = np.log10(out["crps_ratio_vs_reference"])
    out["low_reliability"] = out["crps_ratio_vs_reference"] > (1.0 + args.bad_margin)

    return out.replace([np.inf, -np.inf], np.nan)


def make_edges(x: pd.Series, n_bins: int, q_low: float, q_high: float) -> np.ndarray:
    x = pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    x = x[x > 0]
    if x.empty:
        return np.array([])

    lo = float(x.quantile(q_low))
    hi = float(x.quantile(q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or lo == hi:
        return np.array([])

    return np.logspace(np.log10(max(lo, EPS)), np.log10(hi), n_bins + 1)


def binned_risk_table(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    d = df[[X_COL, Y_COL, "low_reliability", "crps_ratio_vs_reference", "log10_crps_ratio_vs_reference"]].copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d[(d[X_COL] > 0) & (d[Y_COL] > 0)].copy()

    if d.empty:
        return pd.DataFrame(), np.array([]), np.array([])

    x_edges = make_edges(d[X_COL], args.n_x_bins, args.x_quantile_low, args.x_quantile_high)
    y_edges = make_edges(d[Y_COL], args.n_y_bins, args.y_quantile_low, args.y_quantile_high)
    if len(x_edges) < 2 or len(y_edges) < 2:
        return pd.DataFrame(), x_edges, y_edges

    d["x_bin"] = pd.cut(d[X_COL], bins=x_edges, include_lowest=True, duplicates="drop")
    d["y_bin"] = pd.cut(d[Y_COL], bins=y_edges, include_lowest=True, duplicates="drop")
    d = d.dropna(subset=["x_bin", "y_bin"])

    tab = (
        d.groupby(["y_bin", "x_bin"], observed=True)
        .agg(
            n=("low_reliability", "size"),
            risk=("low_reliability", "mean"),
            median_crps_ratio=("crps_ratio_vs_reference", "median"),
            median_log10_crps_ratio=("log10_crps_ratio_vs_reference", "median"),
            x_median=(X_COL, "median"),
            y_median=(Y_COL, "median"),
        )
        .reset_index()
    )

    tab["risk_percent"] = 100.0 * tab["risk"]
    return tab, x_edges, y_edges


def plot_heatmap(df: pd.DataFrame, args: argparse.Namespace, out_dir: Path) -> None:
    tab, x_edges, y_edges = binned_risk_table(df, args)
    if tab.empty:
        raise ValueError("Not enough finite data to create the heatmap.")

    base = f"{args.target_model}_vs_{args.reference_model}_t{args.horizon}"
    # tab.to_csv(out_dir / f"{base}_risk_heatmap_by_cell.csv", index=False)

    n_y = len(y_edges) - 1
    n_x = len(x_edges) - 1
    risk_grid = np.full((n_y, n_x), np.nan)
    n_grid = np.zeros((n_y, n_x), dtype=float)

    for _, row in tab.iterrows():
        xi = np.searchsorted(x_edges, row["x_median"], side="right") - 1
        yi = np.searchsorted(y_edges, row["y_median"], side="right") - 1
        if 0 <= xi < n_x and 0 <= yi < n_y:
            risk_grid[yi, xi] = row["risk"]
            n_grid[yi, xi] = row["n"]

    risk_grid[n_grid < args.min_cell_count] = np.nan

    fig, ax = plt.subplots(figsize=(args.fig_width, args.fig_height))
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        risk_grid,
        shading="auto",
        vmin=0,
        vmax=1,
        cmap=args.cmap,
    )

    cbar = fig.colorbar(mesh, ax=ax, pad=0.06)
    cbar.set_label(
        #f"P(CRPS {args.target_model} > CRPS {args.reference_model} × {1.0 + args.bad_margin:.2f})",
        f"P(CRPS Full Reservoir > CRPS AR(1) × {1.05})",
        fontsize=CBAR_LABEL_SIZE,
        labelpad=25,
    )

    cbar.ax.tick_params(
        labelsize=CBAR_TICK_SIZE,
    )

    if args.annotate:
        for yi in range(n_y):
            for xi in range(n_x):
                if np.isfinite(risk_grid[yi, xi]):
                    x_mid = np.sqrt(x_edges[xi] * x_edges[xi + 1])
                    y_mid = np.sqrt(y_edges[yi] * y_edges[yi + 1])
                    ax.text(
                        x_mid,
                        y_mid,
                        f"{100 * risk_grid[yi, xi]:.0f}%\nn={int(n_grid[yi, xi])}",
                        ha="center",
                        va="center",
                        fontsize=args.annotation_fontsize,
                    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel(
        "|Forecast median − last training value| / historical training std",
        fontsize=AXIS_LABEL_SIZE,
        labelpad=20,
    )
    
    ax.set_ylabel(
        "Forecast IQR / historical IQR",
        fontsize=AXIS_LABEL_SIZE,
        labelpad=20,
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_SIZE,
        pad=8,
    )
    ax.set_title(
        ""
    )

    ax.grid(False)
    fig.tight_layout()

    fig.savefig(out_dir / f"{base}_risk_heatmap_forecast_iqr_over_historical_iqr.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(out_dir / f"{base}_risk_heatmap_forecast_iqr_over_historical_iqr.pdf", bbox_inches="tight")
    plt.close(fig)


def summarize_threshold_risk(
    df: pd.DataFrame,
    out_dir: Path,
    base: str,
) -> pd.DataFrame:
    """
    Estimate empirical probabilities of the Full Reservoir being
    outperformed by the reference model by at least the predefined
    margin, for interpretable D and U thresholds.

    The event definition is taken directly from 'low_reliability',
    ensuring consistency with the heatmap.
    """
    d = (
        df[
            [
                X_COL,
                Y_COL,
                "low_reliability",
            ]
        ]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .copy()
    )

    conditions = {
        "All forecasts": pd.Series(True, index=d.index),
        "D <= 1": d[X_COL] <= 1,
        "D > 1": d[X_COL] > 1,
        "U <= 1": d[Y_COL] <= 1,
        "U > 1": d[Y_COL] > 1,
        "D <= 1 and U <= 1": (d[X_COL] <= 1) & (d[Y_COL] <= 1),
        "D > 1 and U > 1": (d[X_COL] > 1) & (d[Y_COL] > 1),
        "D > 1 and U <= 1": (d[X_COL] > 1) & (d[Y_COL] <= 1),
        "D <= 1 and U > 1": (d[X_COL] <= 1) & (d[Y_COL] > 1),
    }

    rows = []

    for label, mask in conditions.items():
        subset = d.loc[mask]
        n = len(subset)
        n_outperformed = int(subset["low_reliability"].sum())

        rows.append(
            {
                "condition": label,
                "n_forecasts": n,
                "n_outperformed": n_outperformed,
                "probability_outperformed": (
                    n_outperformed / n if n > 0 else np.nan
                ),
                "percent_outperformed": (
                    100 * n_outperformed / n if n > 0 else np.nan
                ),
            }
        )

    summary = pd.DataFrame(rows)

    # summary.to_csv(
    #     out_dir / f"{base}_DU_threshold_outperformance.csv",
    #     index=False,
    # )

    print("\n=== Empirical probability of Full Reservoir being outperformed ===")
    print(
        summary.to_string(
            index=False,
            formatters={
                "probability_outperformed": "{:.3f}".format,
                "percent_outperformed": "{:.1f}".format,
            },
        )
    )

    return summary
    
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", default="reservoir")
    parser.add_argument("--reference-model", default="ar1")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--median-col", default=None, help="Optional forecast median column. Defaults to pred_q50, then dist_q50.")
    parser.add_argument("--min-valid-paths", type=int, default=500)
    parser.add_argument("--no-valid-series-filter", action="store_true")
    parser.add_argument("--bad-margin", type=float, default=0.05)
    parser.add_argument("--n-x-bins", type=int, default=12)
    parser.add_argument("--n-y-bins", type=int, default=12)
    parser.add_argument("--min-cell-count", type=int, default=8, help="Cells with fewer points are left blank.")
    parser.add_argument("--x-quantile-low", type=float, default=0.01)
    parser.add_argument("--x-quantile-high", type=float, default=0.99)
    parser.add_argument("--y-quantile-low", type=float, default=0.01)
    parser.add_argument("--y-quantile-high", type=float, default=0.99)
    parser.add_argument("--annotate", action="store_true", help="Write risk percentage and n inside each non-empty cell.")
    parser.add_argument("--annotation-fontsize", type=int, default=6)
    parser.add_argument("--fig-width", type=float, default=9.5)
    parser.add_argument("--fig-height", type=float, default=7.5)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cmap", default="RdYlGn_r", help="Green = lower risk; red = higher risk.")
    parser.add_argument("--label-fontsize", type=int, default=28)
    parser.add_argument("--tick-fontsize", type=int, default=24)
    parser.add_argument("--title-fontsize", type=int, default=30)
    parser.add_argument("--colorbar-fontsize", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir / f"{args.target_model}_vs_{args.reference_model}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_analysis_table(args)
    base = f"{args.target_model}_vs_{args.reference_model}_t{args.horizon}"

    table_path = out_dir / f"{base}_risk_heatmap_table.csv"
    # df.to_csv(table_path, index=False)

    plot_heatmap(df, args, out_dir)

    summarize_threshold_risk(
        df=df,
        out_dir=out_dir,
        base=base,
    )

    print("Rows analysed:", len(df))
    print("Series analysed:", df["series_id"].nunique())
    print("Low-reliability rate:", round(float(df["low_reliability"].mean()), 4))
    # print("Saved table:", table_path)
    print("Saved outputs to:", out_dir)

    
    rho_D, p_D = spearmanr(
        np.log10(df[X_COL]),
        df["log10_crps_ratio_vs_reference"],
        nan_policy="omit",
    )
    
    rho_U, p_U = spearmanr(
        np.log10(df[Y_COL]),
        df["log10_crps_ratio_vs_reference"],
        nan_policy="omit",
    )
    
    print(f"D: rho={rho_D:.3f}, p={p_D:.3e}")
    print(f"U: rho={rho_U:.3f}, p={p_U:.3e}")


if __name__ == "__main__":
    main()
