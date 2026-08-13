"""
Analyze Spearman correlations among abiotic variables, including NDVI.

Purpose
-------
Create a heatmap to evaluate whether NDVI provides information that is not
already strongly captured by the other abiotic predictors.

Default input:
    data/reservoir_grid_test/biotime_copernicus_monthly_100series_with_ndvi.csv

Outputs:
    figures/abiotic_spearman/abiotic_spearman_heatmap_monthly.png
    figures/abiotic_spearman/abiotic_spearman_heatmap_monthly.pdf
    figures/abiotic_spearman/abiotic_spearman_heatmap_annual.png
    figures/abiotic_spearman/abiotic_spearman_heatmap_annual.pdf
    figures/abiotic_spearman/abiotic_spearman_correlation_table_monthly.csv
    figures/abiotic_spearman/abiotic_spearman_correlation_table_annual.csv
    figures/abiotic_spearman/abiotic_ndvi_summary.txt

Run from project root:
    python analyze_abiotic_spearman_heatmap.py

Optional:
    python analyze_abiotic_spearman_heatmap.py --input path/to/file.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr


DEFAULT_INPUT = Path("data/reservoir_grid_test/biotime_copernicus_monthly_100series_with_ndvi.csv")
OUT_DIR = Path("figures/abiotic_spearman")

# Candidate abiotic variables. The script will use whichever are present.
# Names reflect the current BioTIME/Copernicus pipeline plus reserBUGS NDVI.
CANDIDATE_VARS = [
    "tp",
    "u10",
    "v10",
    "t2m",
    "lai_hv",
    "lai_lv",
    #"swvl1",
    #"swvl2",
    #"swvl3",
    #"swvl4",
    #"slt",
    "NDVI",
]

# Friendlier display labels for the heatmap.
VAR_LABELS = {
    "tp": "Precipitation",
    "u10": "Wind U10",
    "v10": "Wind V10",
    "t2m": "Temperature",
    "lai_hv": "LAI high veg.",
    "lai_lv": "LAI low veg.",
    #"swvl1": "Soil water L1",
    #"swvl2": "Soil water L2",
    #"swvl3": "Soil water L3",
    #"swvl4": "Soil water L4",
    #"slt": "Soil type",
    "NDVI": "NDVI",
}

# Variables for annual aggregation. Precipitation should be summed; most other
# variables are averaged. This mirrors the logic in data_pipeline.py.
SUM_VARS = {"tp"}


def p_to_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    if "valid_time" not in df.columns:
        raise ValueError("Input file must contain a 'valid_time' column.")

    df["valid_time"] = pd.to_datetime(df["valid_time"], errors="raise")
    df["YEAR"] = df["valid_time"].dt.year

    return df


def available_abiotic_vars(df: pd.DataFrame) -> list[str]:
    vars_present = [c for c in CANDIDATE_VARS if c in df.columns]

    # Also catch possible lowercase/alternative NDVI names.
    if "NDVI" not in vars_present:
        ndvi_like = [c for c in df.columns if c.lower() == "ndvi"]
        if ndvi_like:
            df.rename(columns={ndvi_like[0]: "NDVI"}, inplace=True)
            vars_present.append("NDVI")

    if len(vars_present) < 2:
        raise ValueError(
            "Need at least two abiotic variables to compute correlations. "
            f"Found: {vars_present}"
        )

    return vars_present


def make_annual_data(df: pd.DataFrame, vars_present: list[str]) -> pd.DataFrame:
    """Aggregate monthly climate to annual values by site/year.

    Matches the pipeline logic:
    - tp is m/day, so first convert it to monthly total precipitation:
      tp_monthly = tp * days_in_month
    - annual tp is the sum of monthly totals
    - all other numeric abiotic variables are averaged
    """
    df = df.copy()
    df["valid_time"] = pd.to_datetime(df["valid_time"], errors="raise")
    df["YEAR"] = df["valid_time"].dt.year

    if "tp" in vars_present:
        df["tp"] = df["tp"] * df["valid_time"].dt.days_in_month

    group_cols = ["YEAR"]
    if "site_id" in df.columns:
        group_cols = ["site_id"] + group_cols
    elif {"latitude", "longitude"}.issubset(df.columns):
        group_cols = ["latitude", "longitude"] + group_cols

    agg = {}
    for var in vars_present:
        if var == "tp":
            agg[var] = "sum"
        else:
            agg[var] = "mean"

    return (
        df[group_cols + vars_present]
        .groupby(group_cols, as_index=False)
        .agg(agg)
    )


def compute_spearman_table(df: pd.DataFrame, vars_present: list[str]) -> pd.DataFrame:
    """Pairwise Spearman correlations with pairwise complete observations."""
    rows = []
    for v1, v2 in combinations(vars_present, 2):
        pair = df[[v1, v2]].replace([np.inf, -np.inf], np.nan).dropna()
        n = len(pair)

        if n < 5 or pair[v1].nunique() < 2 or pair[v2].nunique() < 2:
            rho, p = np.nan, np.nan
        else:
            rho, p = spearmanr(pair[v1], pair[v2])

        rows.append({
            "var1": v1,
            "var2": v2,
            "rho": rho,
            "p_value": p,
            "n_pairwise": n,
            "abs_rho": abs(rho) if pd.notna(rho) else np.nan,
        })

    return pd.DataFrame(rows).sort_values("abs_rho", ascending=False)


def matrix_from_table(table: pd.DataFrame, vars_present: list[str], value_col: str) -> pd.DataFrame:
    mat = pd.DataFrame(np.nan, index=vars_present, columns=vars_present, dtype=float)
    # Avoid np.fill_diagonal(mat.values, ...) because pandas can expose a read-only view.
    diag_value = 1.0 if value_col == "rho" else np.nan
    for v in vars_present:
        mat.loc[v, v] = diag_value

    for _, row in table.iterrows():
        mat.loc[row["var1"], row["var2"]] = row[value_col]
        mat.loc[row["var2"], row["var1"]] = row[value_col]

    return mat


def plot_heatmap(
    corr: pd.DataFrame,
    pvals: pd.DataFrame,
    nobs: pd.DataFrame,
    out_prefix: Path,
    title: str,
) -> None:
    """Lower-triangle Spearman heatmap with rho, stars and pairwise n."""
    labels = [VAR_LABELS.get(v, v) for v in corr.index]
    corr_plot = corr.copy()
    corr_plot.index = labels
    corr_plot.columns = labels

    pvals_plot = pvals.copy()
    pvals_plot.index = labels
    pvals_plot.columns = labels

    nobs_plot = nobs.copy()
    nobs_plot.index = labels
    nobs_plot.columns = labels

    mask = np.triu(np.ones_like(corr_plot, dtype=bool), k=0)

    size = max(7, 0.65 * len(labels) + 3)
    fig, ax = plt.subplots(figsize=(size, size))

    sns.heatmap(
        corr_plot,
        mask=mask,
        ax=ax,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Spearman rho"},
        annot=False,
    )

    for i, row_var in enumerate(corr_plot.index):
        for j, col_var in enumerate(corr_plot.columns):
            if mask[i, j]:
                continue

            rho = corr_plot.iloc[i, j]
            p = pvals_plot.iloc[i, j]
            n = nobs_plot.iloc[i, j]
            if pd.isna(rho):
                continue

            stars = p_to_stars(p)
            text = f"{rho:.2f}{stars}\nn={int(n)}"
            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    fig.text(
        0.5,
        0.02,
        "Lower triangle only. * p < 0.05, ** p < 0.01, *** p < 0.001. Pairwise complete observations.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def summarize_ndvi(table: pd.DataFrame, scale_label: str) -> str:
    if "NDVI" not in set(table["var1"]).union(set(table["var2"])):
        return f"[{scale_label}] NDVI column not found; no NDVI summary available."

    ndvi_rows = table[(table["var1"] == "NDVI") | (table["var2"] == "NDVI")].copy()
    ndvi_rows["other_var"] = np.where(ndvi_rows["var1"] == "NDVI", ndvi_rows["var2"], ndvi_rows["var1"])
    ndvi_rows = ndvi_rows.sort_values("abs_rho", ascending=False)

    lines = [f"[{scale_label}] NDVI correlations with other abiotic variables:"]
    for _, r in ndvi_rows.iterrows():
        lines.append(
            f"  NDVI vs {r['other_var']}: rho={r['rho']:.3f}, "
            f"p={r['p_value']:.3g}, n={int(r['n_pairwise'])}"
        )

    max_abs = ndvi_rows["abs_rho"].max(skipna=True)
    if pd.isna(max_abs):
        lines.append("  Interpretation: NDVI correlations could not be estimated robustly.")
    elif max_abs >= 0.8:
        lines.append(
            "  Interpretation: NDVI is very strongly correlated with at least one existing variable; "
            "it may add limited independent information."
        )
    elif max_abs >= 0.6:
        lines.append(
            "  Interpretation: NDVI overlaps substantially with at least one existing variable, "
            "but may still add some information."
        )
    else:
        lines.append(
            "  Interpretation: NDVI is not strongly redundant with the existing abiotic variables "
            "by this pairwise Spearman criterion."
        )

    return "\n".join(lines)


def analyze_scale(df: pd.DataFrame, vars_present: list[str], scale_label: str, out_name: str) -> str:
    table = compute_spearman_table(df, vars_present)
    # table.to_csv(OUT_DIR / f"abiotic_spearman_correlation_table_{out_name}.csv", index=False)

    corr = matrix_from_table(table, vars_present, "rho")
    pvals = matrix_from_table(table, vars_present, "p_value")
    nobs = matrix_from_table(table, vars_present, "n_pairwise")

    plot_heatmap(
        corr=corr,
        pvals=pvals,
        nobs=nobs,
        out_prefix=OUT_DIR / f"abiotic_spearman_heatmap_{out_name}",
        title=f"Abiotic variable Spearman correlations ({scale_label})",
    )

    return summarize_ndvi(table, scale_label)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(args.input)
    vars_present = available_abiotic_vars(df)

    print("Input:", args.input)
    print("Rows:", len(df))
    print("Abiotic variables used:", vars_present)

    # Monthly analysis: useful to inspect direct covariation in the raw time series.
    monthly_summary = analyze_scale(
        df=df,
        vars_present=vars_present,
        scale_label="monthly",
        out_name="monthly",
    )

    # Annual analysis: useful because the forecasting pipeline aggregates climate
    # variables to annual values before model fitting.
    annual_df = make_annual_data(df, vars_present)
    annual_summary = analyze_scale(
        df=annual_df,
        vars_present=vars_present,
        scale_label="annual",
        out_name="annual",
    )

    missing = df[vars_present].isna().mean().sort_values(ascending=False)
    missing_text = "\n".join(f"  {k}: {v:.3f}" for k, v in missing.items())

    summary = (
        "Abiotic Spearman correlation analysis\n"
        "=====================================\n\n"
        f"Input file: {args.input}\n"
        f"Rows monthly: {len(df)}\n"
        f"Rows annual: {len(annual_df)}\n"
        f"Variables: {', '.join(vars_present)}\n\n"
        "Missing fraction by variable, monthly data:\n"
        f"{missing_text}\n\n"
        f"{monthly_summary}\n\n"
        f"{annual_summary}\n"
    )

    # (OUT_DIR / "abiotic_ndvi_summary.txt").write_text(summary, encoding="utf-8")

    print(summary)
    print("Saved outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()
