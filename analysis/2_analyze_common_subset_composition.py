"""
Analyze taxonomic, study, and geographic composition of the full forecasting
set and the common model-comparison subset.

Purpose
-------
This script compares the original valid dataset (e.g. 2,858 time series) with
the subset of time series retained for direct model comparisons (e.g. 1,094
series for which all models produced complete ensembles across all horizons).

It reports whether the common comparison subset differs strongly from the full
set in:
    1. taxonomic composition, especially insect order;
    2. study representation;
    3. sampling-location / geographic representation;
    4. optional broad geographic regions.

Expected inputs
---------------
Full valid dataset:
    data/forecast_clean.csv

Common comparison subset produced by analyze_forecast_availability.py:
    figures/forecast_availability/common_series_all_models.csv

Outputs
-------
figures/common_subset_composition/
    order_composition_barplot.png/pdf
    region_composition_barplot.png/pdf  if region column is available/created

Run
---
python analysis/analyze_common_subset_composition.py

Optional examples
-----------------
Use a different common-subset file:
python analysis/analyze_common_subset_composition.py \
  --common-series-file figures/forecast_availability/common_series_all_models.csv

Add broad regions using longitude/latitude heuristic:
python analysis/analyze_common_subset_composition.py --infer-regions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import requests
import time

DEFAULT_FULL_FILE = Path("data/forecast_clean.csv")
DEFAULT_COMMON_FILE = Path("figures/forecast_availability/common_series_all_models.csv")
DEFAULT_OUT_DIR = Path("figures/common_subset_composition")


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return first matching column, case-insensitive."""
    lower_to_original = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_to_original:
            return lower_to_original[cand.lower()]
    return None


def add_series_id(df: pd.DataFrame) -> pd.DataFrame:
    """Build the species-location identifier used in the forecasting scripts."""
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


def collapse_to_time_series(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per species-location time series."""
    if "series_id" not in df.columns:
        df = add_series_id(df)
    return df.sort_values(["series_id"]).drop_duplicates("series_id").copy()


def infer_broad_region(lat: float, lon: float) -> str:
    """Approximate broad regions used for descriptive summaries.

    This heuristic is intentionally broad and should be checked against the map.
    It is only used when no region column is available and --infer-regions is set.
    """
    if pd.isna(lat) or pd.isna(lon):
        return "Unknown"
    # South Korea / East Asia sites.
    if 110 <= lon <= 150 and 20 <= lat <= 50:
        return "East Asia"
    # Europe including UK/Ireland/Scandinavia/Central Europe.
    if -15 <= lon <= 40 and 35 <= lat <= 72:
        return "Europe"
    # North America, broad enough for southwestern US.
    if -170 <= lon <= -50 and 15 <= lat <= 75:
        return "North America"
    return "Other"

def gbif_lookup_species(species_name: str) -> dict:
    """
    Resolve taxonomy from GBIF Backbone.
    """
    url = "https://api.gbif.org/v1/species/match"

    try:
        r = requests.get(
            url,
            params={"name": species_name},
            timeout=20,
        )

        if r.status_code != 200:
            return {}

        d = r.json()

        return {
            "species": species_name,
            "order": d.get("order"),
            "family": d.get("family"),
            "class": d.get("class"),
            "phylum": d.get("phylum"),
        }

    except Exception:
        return {}

def build_taxonomy_cache(
    species_names,
    cache_file: Path,
):
    """
    Download taxonomy once and save locally.
    """

    if cache_file.exists():
        return pd.read_csv(cache_file)

    records = []

    species_names = sorted(set(species_names))

    print(
        f"\nResolving taxonomy for "
        f"{len(species_names)} species from GBIF..."
    )

    for i, sp in enumerate(species_names, start=1):

        if i % 50 == 0:
            print(f"{i}/{len(species_names)}")

        rec = gbif_lookup_species(sp)

        if rec:
            records.append(rec)

        time.sleep(0.05)

    tax = pd.DataFrame(records)

    tax.to_csv(cache_file, index=False)

    return tax

def add_region_column(df: pd.DataFrame, infer_regions: bool) -> tuple[pd.DataFrame, str | None]:
    """Find or optionally infer a broad geographic region column."""
    region_col = find_column(df, ["region", "REGION", "broad_region", "continent"])
    if region_col is not None:
        return df, region_col

    if not infer_regions:
        return df, None

    out = df.copy()
    out["broad_region_inferred"] = [
        infer_broad_region(lat, lon)
        for lat, lon in zip(pd.to_numeric(out["LATITUDE"], errors="coerce"),
                            pd.to_numeric(out["LONGITUDE"], errors="coerce"))
    ]
    return out, "broad_region_inferred"


def composition_table(
    full: pd.DataFrame,
    common_ids: set[str],
    column: str,
    label: str,
) -> pd.DataFrame:
    """Create composition table for full vs common subset."""
    full_tmp = full.copy()
    full_tmp[column] = full_tmp[column].fillna("Unknown").astype(str)
    common_tmp = full_tmp[full_tmp["series_id"].isin(common_ids)].copy()

    full_counts = full_tmp[column].value_counts(dropna=False).rename("n_full")
    common_counts = common_tmp[column].value_counts(dropna=False).rename("n_common")

    out = pd.concat([full_counts, common_counts], axis=1).fillna(0).reset_index()
    out = out.rename(columns={"index": label, column: label})
    if label not in out.columns:
        out = out.rename(columns={out.columns[0]: label})

    out["n_full"] = out["n_full"].astype(int)
    out["n_common"] = out["n_common"].astype(int)
    out["percent_full"] = 100 * out["n_full"] / out["n_full"].sum()
    out["percent_common"] = 100 * out["n_common"] / out["n_common"].sum()
    out["percentage_point_change"] = out["percent_common"] - out["percent_full"]
    out["retention_percent"] = np.where(
        out["n_full"] > 0,
        100 * out["n_common"] / out["n_full"],
        np.nan,
    )
    return out.sort_values("n_full", ascending=False).reset_index(drop=True)


def simple_summary(full: pd.DataFrame, common_ids: set[str], species_col: str | None) -> pd.DataFrame:
    common = full[full["series_id"].isin(common_ids)].copy()
    rows = [
        {"dataset": "Full dataset", "n_time_series": full["series_id"].nunique()},
        {"dataset": "Common comparison subset", "n_time_series": common["series_id"].nunique()},
    ]
    if species_col is not None:
        rows[0]["n_species"] = full[species_col].nunique(dropna=True)
        rows[1]["n_species"] = common[species_col].nunique(dropna=True)
    if "STUDY_ID" in full.columns:
        rows[0]["n_studies"] = full["STUDY_ID"].nunique(dropna=True)
        rows[1]["n_studies"] = common["STUDY_ID"].nunique(dropna=True)
    if {"LATITUDE", "LONGITUDE"}.issubset(full.columns):
        loc_full = full[["LATITUDE", "LONGITUDE"]].drop_duplicates()
        loc_common = common[["LATITUDE", "LONGITUDE"]].drop_duplicates()
        rows[0]["n_sampling_locations"] = len(loc_full)
        rows[1]["n_sampling_locations"] = len(loc_common)
    out = pd.DataFrame(rows)
    out["percent_of_full_time_series"] = 100 * out["n_time_series"] / rows[0]["n_time_series"]
    return out


def plot_composition(table: pd.DataFrame, category_col: str, title: str, out_prefix: Path, top_n: int = 12) -> None:
    """Plot full vs common composition percentages for top categories."""
    d = table.head(top_n).copy()
    d = d.sort_values("percent_full", ascending=True)

    y = np.arange(len(d))
    height = 0.38

    fig, ax = plt.subplots(figsize=(7.0, max(3.5, 0.36 * len(d) + 1.4)))
    ax.barh(y - height / 2, d["percent_full"], height, label="Full dataset")
    ax.barh(y + height / 2, d["percent_common"], height, label="Common subset")
    ax.set_yticks(y)
    ax.set_yticklabels(d[category_col])
    ax.set_xlabel("Percentage of time series")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare composition of full dataset and common model-comparison subset.")
    parser.add_argument("--full-file", type=Path, default=DEFAULT_FULL_FILE)
    parser.add_argument("--common-series-file", type=Path, default=DEFAULT_COMMON_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--infer-regions", action="store_true", help="Infer broad regions from latitude/longitude if no region column exists.")
    parser.add_argument("--order-col", default=None, help="Optional taxonomic order column name.")
    parser.add_argument("--species-col", default=None, help="Optional species name column. Defaults to valid_name or species.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.full_file.exists():
        raise FileNotFoundError(f"Full dataset file not found: {args.full_file}")
    if not args.common_series_file.exists():
        raise FileNotFoundError(f"Common-series file not found: {args.common_series_file}")

    full_raw = pd.read_csv(args.full_file)
    full = collapse_to_time_series(full_raw)

    common = pd.read_csv(args.common_series_file)
    if "series_id" not in common.columns:
        raise ValueError(f"{args.common_series_file} must contain a 'series_id' column.")
    common_ids = set(common["series_id"].astype(str))

    # Keep only IDs present in the full dataset.
    common_ids = common_ids & set(full["series_id"].astype(str))

    species_col = args.species_col or ("valid_name" if "valid_name" in full.columns else "species" if "species" in full.columns else None)
    order_col = args.order_col or find_column(
        full,
        ["order", "ORDER", "taxon_order", "taxonomic_order"]
    )
    
    if order_col is None and species_col is not None:
    
        cache_file = args.out_dir / "gbif_taxonomy_cache.csv"
    
        taxonomy = build_taxonomy_cache(
            full[species_col].dropna().unique(),
            cache_file,
        )
    
        if len(taxonomy):
    
            full = full.merge(
                taxonomy[
                    [
                        "species",
                        "order",
                        "family",
                        "class",
                    ]
                ],
                left_on=species_col,
                right_on="species",
                how="left",
            )
    
            order_col = "order"
    
            print(
                f"\nResolved taxonomy for "
                f"{taxonomy['species'].nunique()} species."
            )

    full, region_col = add_region_column(full, infer_regions=args.infer_regions)

    summary = simple_summary(full, common_ids, species_col=species_col)
    # summary.to_csv(args.out_dir / "full_vs_common_summary.csv", index=False)

    common_metadata = full[full["series_id"].isin(common_ids)].copy()
    # common_metadata.to_csv(args.out_dir / "common_subset_series_metadata.csv", index=False)

    print("\n=== Full vs common subset summary ===")
    print(summary.to_string(index=False))

    if order_col is not None:
        order_tab = composition_table(full, common_ids, order_col, "order")
        # order_tab.to_csv(args.out_dir / "taxonomic_order_composition.csv", index=False)
        plot_composition(order_tab, "order", "Taxonomic composition", args.out_dir / "order_composition_barplot")
        print("\n=== Taxonomic order composition ===")
        print(order_tab.to_string(index=False))
    else:
        print("\nWARNING: No taxonomic order column found. Use --order-col if available.")

    if "STUDY_ID" in full.columns:
        study_tab = composition_table(full, common_ids, "STUDY_ID", "study_id")
        # study_tab.to_csv(args.out_dir / "study_composition.csv", index=False)
        print("\n=== Study composition ===")
        print(study_tab.to_string(index=False))

    if {"LATITUDE", "LONGITUDE"}.issubset(full.columns):
        full["location_id"] = full["LATITUDE"].astype(str) + "__" + full["LONGITUDE"].astype(str)
        loc_tab = composition_table(full, common_ids, "location_id", "location_id")
        # loc_tab.to_csv(args.out_dir / "location_composition.csv", index=False)
        print("\n=== Top sampling-location composition ===")
        print(loc_tab.head(20).to_string(index=False))

    if region_col is not None:
        region_tab = composition_table(full, common_ids, region_col, "region")
        # region_tab.to_csv(args.out_dir / "region_composition.csv", index=False)
        plot_composition(region_tab, "region", "Broad geographic composition", args.out_dir / "region_composition_barplot")
        print("\n=== Region composition ===")
        print(region_tab.to_string(index=False))
    else:
        print("\nNo region column found. Re-run with --infer-regions to create broad regions from coordinates.")

    print(f"\nOutputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
