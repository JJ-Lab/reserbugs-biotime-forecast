import os
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
FIG_DIR = "figures/models_comparison"
os.makedirs(FIG_DIR, exist_ok=True)

PANEL_LABELS = ["A", "B", "C"]
PANEL_TITLES = {
    "Type M error (raw)": "Type M error",
    "Type M error skill": "Type M skill",
    "CRPS skill": "CRPS skill",
}


MODELS = [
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

BASELINE = "mean"
REQUIRED_HORIZONS = 5
MIN_VALID_PATHS = 500

# Metrics used in the new figures.
# Type M is plotted both raw and as skill.
# CRPS is plotted only as skill.
TYPE_M_METRIC = "type_m_median"
CRPS_METRIC = "CRPS"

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

MODEL_ORDER = [
    "Mean",
    "Persistence",
    "RW + drift",
    "AR(1)",
    "Auto-ARIMA",
    "Random forest",
    "Basic reservoir",
    "Full reservoir",
    "Tweedie GLM",
]

BASELINE_LABEL = MODEL_LABELS[BASELINE]
SKILL_MODEL_ORDER = [m for m in MODEL_ORDER if m != BASELINE_LABEL]

MODEL_COLORS = {
    "Mean": "#D55E00",
    "Persistence": "#555555",
    "RW + drift": "#CC79A7",
    "AR(1)": "#0072B2",
    "Auto-ARIMA": "#E69F00",
    "Random forest": "#6A3D9A",
    "Basic reservoir": "#56B4E9",
    "Full reservoir": "#009E73",
    "Tweedie GLM": "#7F7F7F",
}

VALID_SERIES_FILE = os.path.join("data", "forecast_clean.csv")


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


def load_valid_series_ids():
    valid = pd.read_csv(VALID_SERIES_FILE)
    valid = add_series_id(valid)
    return set(valid["series_id"])


def load_forecasts():
    dfs = []
    for model in MODELS:
        path = os.path.join(RESULTS_DIR, model, f"forecast_{model}.csv")
        if not os.path.exists(path):
            print(f"Missing: {path}")
            continue

        df = pd.read_csv(path)
        df["model_name"] = model
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError("No forecast files found in RESULTS_DIR.")

    df = pd.concat(dfs, ignore_index=True)
    df = add_series_id(df)
    df["model_label"] = df["model_name"].map(MODEL_LABELS)
    return df


def filter_min_valid_paths(df, min_valid_paths=MIN_VALID_PATHS):
    df = df.copy()
    if "n_valid_paths" not in df.columns:
        print("Column n_valid_paths not found. Skipping valid-path filter.")
        return df

    before = df["series_id"].nunique()
    has_path_diag = df["n_valid_paths"].notna()
    valid_rows = (~has_path_diag) | (df["n_valid_paths"] >= min_valid_paths)
    df = df[valid_rows].copy()
    after = df["series_id"].nunique()

    print(f"Series before valid-path filter: {before}")
    print(f"Rows removed by valid-path filter: {(~valid_rows).sum()}")
    print(f"Series after valid-path filter: {after}")
    return df


def filter_complete_forecast_series(df, required_horizons=REQUIRED_HORIZONS):
    df = df.copy()
    time_col = "YEAR" if "YEAR" in df.columns else "relative_YEAR" if "relative_YEAR" in df.columns else None

    sort_cols = ["model_name", "series_id"] + ([time_col] if time_col else [])
    df = df.sort_values(sort_cols)

    counts = (
        df.groupby(["series_id", "model_name"])
        .size()
        .reset_index(name="n_forecast_steps")
    )

    complete = counts[counts["n_forecast_steps"] == required_horizons]
    n_models = df["model_name"].nunique()
    complete_series = complete.groupby("series_id")["model_name"].nunique()
    complete_series_ids = complete_series[complete_series == n_models].index

    print("Series before complete-horizon filter:", df["series_id"].nunique())
    print("Series after complete-horizon filter:", len(complete_series_ids))

    return df[df["series_id"].isin(complete_series_ids)].copy()


def add_forecast_horizon(df):
    df = df.copy()
    sort_cols = ["model_name", "series_id"]
    if "YEAR" in df.columns:
        sort_cols.append("YEAR")
    elif "relative_YEAR" in df.columns:
        sort_cols.append("relative_YEAR")

    df = df.sort_values(sort_cols)
    df["forecast_horizon"] = df.groupby(["model_name", "series_id"]).cumcount() + 1
    return df[df["forecast_horizon"].between(1, REQUIRED_HORIZONS)].copy()


def compute_horizon_metrics(df, baseline_model=BASELINE):
    """Return raw Type M and skill scores by model, series, and forecast horizon."""
    df = add_forecast_horizon(df)

    df[TYPE_M_METRIC] = pd.to_numeric(df[TYPE_M_METRIC], errors="coerce")
    df[CRPS_METRIC] = pd.to_numeric(df[CRPS_METRIC], errors="coerce")
    
    horizon_perf = (
        df.groupby(["model_name", "model_label", "series_id", "forecast_horizon"])
        [[TYPE_M_METRIC, CRPS_METRIC]]
        .mean()
        .reset_index()
    )

    baseline = horizon_perf[horizon_perf["model_name"] == baseline_model].copy()
    baseline = baseline.rename(columns={
        TYPE_M_METRIC: f"{TYPE_M_METRIC}_baseline",
        CRPS_METRIC: f"{CRPS_METRIC}_baseline",
    })
    baseline = baseline[[
        "series_id",
        "forecast_horizon",
        f"{TYPE_M_METRIC}_baseline",
        f"{CRPS_METRIC}_baseline",
    ]]

    out = horizon_perf.merge(baseline, on=["series_id", "forecast_horizon"], how="inner")

    out[f"{TYPE_M_METRIC}_skill"] = 1 - out[TYPE_M_METRIC] / out[f"{TYPE_M_METRIC}_baseline"]
    out[f"{CRPS_METRIC}_skill"] = 1 - out[CRPS_METRIC] / out[f"{CRPS_METRIC}_baseline"]

    return out


def build_t_plus_1_plot_data(horizon_df):
    t1 = horizon_df[horizon_df["forecast_horizon"] == 1].copy()

    raw_type_m = t1[["model_name", "model_label", "series_id", TYPE_M_METRIC]].rename(
        columns={TYPE_M_METRIC: "value"}
    )
    raw_type_m["panel"] = "Type M error (raw)"
    raw_type_m["kind"] = "raw"

    type_m_skill = t1[["model_name", "model_label", "series_id", f"{TYPE_M_METRIC}_skill"]].rename(
        columns={f"{TYPE_M_METRIC}_skill": "value"}
    )
    type_m_skill = type_m_skill[type_m_skill["model_name"] != BASELINE]
    type_m_skill["panel"] = "Type M error skill"
    type_m_skill["kind"] = "skill"

    crps_skill = t1[["model_name", "model_label", "series_id", f"{CRPS_METRIC}_skill"]].rename(
        columns={f"{CRPS_METRIC}_skill": "value"}
    )
    crps_skill = crps_skill[crps_skill["model_name"] != BASELINE]
    crps_skill["panel"] = "CRPS skill"
    crps_skill["kind"] = "skill"

    return pd.concat([raw_type_m, type_m_skill, crps_skill], ignore_index=True)


def build_horizon_plot_data(horizon_df):
    raw_type_m = horizon_df[["model_name", "model_label", "series_id", "forecast_horizon", TYPE_M_METRIC]].rename(
        columns={TYPE_M_METRIC: "value"}
    )
    raw_type_m["panel"] = "Type M error (raw)"
    raw_type_m["kind"] = "raw"

    type_m_skill = horizon_df[["model_name", "model_label", "series_id", "forecast_horizon", f"{TYPE_M_METRIC}_skill"]].rename(
        columns={f"{TYPE_M_METRIC}_skill": "value"}
    )
    type_m_skill = type_m_skill[type_m_skill["model_name"] != BASELINE]
    type_m_skill["panel"] = "Type M error skill"
    type_m_skill["kind"] = "skill"

    crps_skill = horizon_df[["model_name", "model_label", "series_id", "forecast_horizon", f"{CRPS_METRIC}_skill"]].rename(
        columns={f"{CRPS_METRIC}_skill": "value"}
    )
    crps_skill = crps_skill[crps_skill["model_name"] != BASELINE]
    crps_skill["panel"] = "CRPS skill"
    crps_skill["kind"] = "skill"

    return pd.concat([raw_type_m, type_m_skill, crps_skill], ignore_index=True)


def add_bottom_legend(fig, labels, y=0.02, ncol=4):
    handles = [
        plt.Line2D([0], [0], color=MODEL_COLORS[label], marker="o", markersize=12, linewidth=5, label=label)
        for label in labels
        if label in MODEL_COLORS
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=22)



def style_faceted_panels(axes, panel_order, label_x=-0.16, label_y=1.08):
    """Improve legibility for manuscript-sized multi-panel figures."""
    for ax, panel, letter in zip(axes, panel_order, PANEL_LABELS):
        ax.set_title(PANEL_TITLES.get(panel, panel), fontsize=24, pad=14, fontweight="bold")
        ax.text(
            label_x,
            label_y,
            letter,
            transform=ax.transAxes,
            fontsize=30,
            fontweight="bold",
            va="top",
            ha="left",
        )
        ax.tick_params(axis="both", labelsize=21)
        ax.xaxis.label.set_size(22)
        ax.yaxis.label.set_size(22)


def plot_fig1_t_plus_1_boxplots_vertical(horizon_df):
    """Alternative Figure 1: panels stacked vertically with transparent jittered points."""
    plot_df = build_t_plus_1_plot_data(horizon_df).dropna(subset=["value"]).copy()

    # Keep the same model ordering logic as the original Figure 1 so the comparison is direct.
    raw_rank = (
        plot_df[plot_df["panel"] == "Type M error (raw)"]
        .groupby("model_label")["value"]
        .median()
        .rank(method="min", ascending=True)
    )

    crps_rank = (
        plot_df[plot_df["panel"] == "CRPS skill"]
        .groupby("model_label")["value"]
        .median()
        .rank(method="min", ascending=False)
    )

    combined_rank = (raw_rank + crps_rank).sort_values()
    model_order = combined_rank.index.tolist()

    print("\n=== Combined ranking for alternative Figure 1 ===")
    print(
        pd.DataFrame({
            "raw_rank": raw_rank,
            "crps_rank": crps_rank,
            "combined": raw_rank + crps_rank,
        }).sort_values("combined")
    )

    panel_order = ["Type M error (raw)", "Type M error skill", "CRPS skill"]
    xlabel_map = {
        "Type M error (raw)": "Raw error",
        "Type M error skill": "Skill vs mean",
        "CRPS skill": "Skill vs mean",
    }

    # Taller, narrower layout: A, B and C stacked vertically.
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.5, 16.0),
        sharey=True,
        constrained_layout=False,
    )

    for i, (ax, panel, letter) in enumerate(zip(axes, panel_order, PANEL_LABELS)):
        panel_df = plot_df[plot_df["panel"] == panel].copy()

        sns.boxplot(
            data=panel_df,
            x="value",
            y="model_label",
            hue="model_label",
            order=model_order,
            hue_order=MODEL_ORDER,
            palette=MODEL_COLORS,
            showfliers=False,
            dodge=False,
            linewidth=2,
            ax=ax,
        )

        # Remove duplicate legends produced by boxplot + stripplot.
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

        ax.set_title(PANEL_TITLES.get(panel, panel), fontsize=24, pad=14, fontweight="bold")
        ax.text(
            -0.16,
            1.08,
            letter,
            transform=ax.transAxes,
            fontsize=30,
            fontweight="bold",
            va="top",
            ha="left",
        )

        ax.set_ylabel("")
        ax.set_xlabel(xlabel_map[panel], fontsize=22)
        ax.tick_params(axis="both", labelsize=21)

        if "skill" in panel.lower():
            ax.axvline(0, color="black", linewidth=1.5, linestyle="--")

        if panel == "Type M error skill":
            ax.set_xlim(-3.1, 1.1)
            ax.set_xticks([-3, -2, -1, 0, 1])

        if panel == "CRPS skill":
            ax.set_xlim(-4.5, 1.1)
            ax.set_xticks([-4, -2, 0, 1])

        # Make box/whisker lines easy to see on top of the jittered points.
        for artist in ax.artists:
            artist.set_linewidth(2)
        for line in ax.lines:
            line.set_linewidth(2)
            line.set_zorder(3)

    fig.subplots_adjust(left=0.33, right=0.98, top=0.96, bottom=0.06, hspace=0.38)

    out_png = os.path.join(FIG_DIR, "figure_1_t_plus_1_error_comparison_vertical.png")
    out_pdf = os.path.join(FIG_DIR, "figure_1_t_plus_1_error_comparison_vertical.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

def plot_fig2_horizon_prediction(horizon_df):
    plot_df = build_horizon_plot_data(horizon_df).dropna(subset=["value"])
    plot_df = plot_df[plot_df["model_name"] != BASELINE].copy()
    
    summary = (
        plot_df
        .groupby(["model_name", "model_label", "forecast_horizon", "panel", "kind"])["value"]
        .agg(
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )

    panel_order = ["Type M error (raw)", "Type M error skill", "CRPS skill"]

    g = sns.FacetGrid(
        summary,
        row="panel",
        row_order=panel_order,
        sharex=True,
        sharey=False,
        height=4.8,
        aspect=1.8,
    )
    
    def lineplot_with_iqr(data, **kwargs):
        ax = plt.gca()
        order = MODEL_ORDER if data["kind"].iloc[0] == "raw" else SKILL_MODEL_ORDER

        for model_label in order:
            d = data[data["model_label"] == model_label].sort_values("forecast_horizon")
            if d.empty:
                continue

            x = d["forecast_horizon"].to_numpy(dtype=float)
            y = d["median"].to_numpy(dtype=float)
            q25 = d["q25"].to_numpy(dtype=float)
            q75 = d["q75"].to_numpy(dtype=float)
            color = MODEL_COLORS.get(model_label)

            ax.plot(
                x, y,
                marker="o",
                markersize=8,
                linewidth=3,
                color=color,
                label=model_label,
                zorder=3,
            )
            
            # Ribbon
            ax.fill_between(
                x,
                q25,
                q75,
                color=color,
                alpha=0.15,
                linewidth=0,
                zorder=1,
            )
            
            # Borde inferior
            ax.plot(
                x,
                q25,
                color=color,
                linestyle=":",
                linewidth=1.2,
                zorder=2,
            )
            
            # Borde superior
            ax.plot(
                x,
                q75,
                color=color,
                linestyle=":",
                linewidth=1.2,
                zorder=2,
            )

    g.map_dataframe(lineplot_with_iqr)

    for ax, panel in zip(g.axes.flat, panel_order):
        ax.set_xlabel("Forecast horizon")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylabel("Raw error" if panel.endswith("(raw)") else "Skill vs mean")
        if "skill" in panel.lower():
            ax.axhline(0, color="black", linewidth=3, linestyle=":")

    g.set_titles("")
    style_faceted_panels(g.axes.flat, panel_order, label_x=-0.15, label_y=1.08)
    #g.fig.suptitle("Figure 2. Horizon prediction across models", y=1.03)
    g.fig.subplots_adjust(
        left=0.12,
        right=0.98,
        top=0.97,
        bottom=0.18,
        hspace=0.30,
    )

    labels = [m for m in MODEL_ORDER if m in plot_df["model_label"].unique()]
    add_bottom_legend(
        g.fig,
        labels,
        y=0.02,
        ncol=5,
    )

    out_png = os.path.join(FIG_DIR, "figure_2_horizon_prediction_vertical.png")
    out_pdf = os.path.join(FIG_DIR, "figure_2_horizon_prediction_vertical.pdf")
    g.fig.savefig(out_png, dpi=300, bbox_inches="tight")
    g.fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(g.fig)


def check_t_plus_1_consistency(horizon_df):
    fig1 = (
        build_t_plus_1_plot_data(horizon_df)
        .dropna(subset=["value"])
    )

    fig2_h1 = (
        build_horizon_plot_data(horizon_df)
        .query("forecast_horizon == 1")
        .drop(columns="forecast_horizon")
        .dropna(subset=["value"])
    )

    check = fig1.merge(
        fig2_h1,
        on=["model_name", "model_label", "series_id", "panel", "kind"],
        suffixes=("_fig1", "_fig2"),
        how="outer",
        indicator=True,
    )

    print("\n=== t+1 consistency check: Figure 1 vs Figure 2 ===")
    print(check["_merge"].value_counts())

    both = check[check["_merge"] == "both"].copy()
    both["abs_diff"] = (both["value_fig1"] - both["value_fig2"]).abs()

    print("Max absolute difference:", both["abs_diff"].max())
    print("Mean absolute difference:", both["abs_diff"].mean())

    problems = both[both["abs_diff"] > 1e-12]

    if problems.empty:
        print("OK: t+1 values are identical in Figure 1 and Figure 2.")
    else:
        print("WARNING: some t+1 values differ.")
        print(problems.head(20))

    unmatched = check[check["_merge"] != "both"]
    if not unmatched.empty:
        print("WARNING: rows present in only one figure input.")
        print(unmatched.head(20))


def check_rf_vs_reservoir(horizon_df):
    t1 = horizon_df[horizon_df["forecast_horizon"] == 1].copy()

    paired = t1.pivot_table(
        index="series_id",
        columns="model_label",
        values=[
            TYPE_M_METRIC,
            f"{TYPE_M_METRIC}_skill",
            f"{TYPE_M_METRIC}_baseline",
        ]
    )

    print("\n=== RF vs Reservoir diagnostic ===")

    print("\nMedian raw Type M")
    print(
        paired[TYPE_M_METRIC][
            ["Random forest", "Full reservoir"]
        ].median()
    )

    print("\nMedian Type M skill")
    print(
        paired[f"{TYPE_M_METRIC}_skill"][
            ["Random forest", "Full reservoir"]
        ].median()
    )

    print("\nMedian persistence baseline")
    print(
        paired[f"{TYPE_M_METRIC}_baseline"].median()
    )

    print("\nFraction of series where reservoir raw < RF raw")
    print(
        (
            paired[TYPE_M_METRIC]["Full reservoir"]
            <
            paired[TYPE_M_METRIC]["Random forest"]
        ).mean()
    )

    print("\nFraction of series where reservoir skill > RF skill")
    print(
        (
            paired[f"{TYPE_M_METRIC}_skill"]["Full reservoir"]
            >
            paired[f"{TYPE_M_METRIC}_skill"]["Random forest"]
        ).mean()
    )


def inspect_rf_vs_reservoir_distribution(horizon_df):
    t1 = horizon_df[horizon_df["forecast_horizon"] == 1].copy()

    paired = t1.pivot_table(
        index="series_id",
        columns="model_label",
        values=[
            TYPE_M_METRIC,
            f"{TYPE_M_METRIC}_skill",
        ]
    )

    diff_raw = (
        paired[TYPE_M_METRIC]["Random forest"]
        - paired[TYPE_M_METRIC]["Full reservoir"]
    )

    diff_skill = (
        paired[f"{TYPE_M_METRIC}_skill"]["Full reservoir"]
        - paired[f"{TYPE_M_METRIC}_skill"]["Random forest"]
    )

    print("\n=== Raw difference quantiles (RF - Reservoir) ===")
    print(diff_raw.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]))

    print("\n=== Skill difference quantiles (Reservoir - RF) ===")
    print(diff_skill.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]))



def inspect_persistence_baseline(horizon_df):
    t1 = horizon_df[horizon_df["forecast_horizon"] == 1].copy()

    baseline = t1[f"{TYPE_M_METRIC}_baseline"]

    print("\n=== Persistence baseline diagnostics ===")
    print(baseline.describe())

    print("\nQuantiles")
    print(
        baseline.quantile(
            [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5]
        )
    )

    print("\nNumber of near-zero baselines")
    print((baseline < 0.01).sum())

    print("\nFraction near-zero")
    print((baseline < 0.01).mean())

def main():
    valid_ids = load_valid_series_ids()
    df = load_forecasts()
    df = df[df["series_id"].isin(valid_ids)].copy()

    print("Series in valid file:", len(valid_ids))
    print("Series after valid-file filter:", df["series_id"].nunique())

    df = filter_min_valid_paths(df, min_valid_paths=MIN_VALID_PATHS)
    df = filter_complete_forecast_series(df, required_horizons=REQUIRED_HORIZONS)

    print("Series used in plots:", df["series_id"].nunique())

    sns.set_theme(style="whitegrid", context="paper", font_scale=2.0)
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 18,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    horizon_df = compute_horizon_metrics(df, baseline_model=BASELINE)
    # horizon_df.to_csv(os.path.join(FIG_DIR, "new_horizon_metrics_and_skill.csv"), index=False)

    check_t_plus_1_consistency(horizon_df)
    check_rf_vs_reservoir(horizon_df)
    inspect_rf_vs_reservoir_distribution(horizon_df)
    inspect_persistence_baseline(horizon_df)

    # plot_fig1_t_plus_1_boxplots(horizon_df)
    plot_fig1_t_plus_1_boxplots_vertical(horizon_df)
    plot_fig2_horizon_prediction(horizon_df)
    # plot_type_m_distributions(horizon_df, horizon=1)

    print("Saved new figures to:", FIG_DIR)


if __name__ == "__main__":
    main()
