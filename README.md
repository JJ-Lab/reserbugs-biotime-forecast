# reserBUGS–BioTIME forecasting analysis

Reproducible forecasting and analysis workflow for the manuscript:

**reserBUGS: A reservoir computing framework for probabilistic forecasting of ecological abundance time series**

This repository contains the study-specific code used to prepare the BioTIME insect abundance data, run the forecasting models, calculate forecast-performance metrics, and reproduce the figures and numerical summaries reported in the manuscript and Supporting Information.

The general-purpose `reserBUGS` package is developed separately. This repository contains the analysis pipeline used to evaluate that framework on the BioTIME dataset and compare it with statistical and machine-learning benchmarks.

## Study overview

The study evaluates near-term abundance forecasts for insect population time series derived from BioTIME 2.0. The workflow combines annual abundance observations with environmental predictors, reserves the final five years of each time series for independent evaluation, and generates forecasts from one to five years ahead.

The forecasting comparison includes:

- Mean
- Persistence
- Random walk with drift
- AR(1)
- Auto-ARIMA
- Tweedie GLM
- Quantile Random Forest
- Basic Reservoir
- Full Reservoir

The Basic Reservoir uses historical abundance dynamics, whereas the Full Reservoir additionally uses environmental predictors.

For the main analyses, probabilistic forecasts are represented by ensembles of 500 trajectories. Forecast performance is evaluated using magnitude-based and probabilistic metrics, including Type-M error, CRPS, Dawid-Sebastiani score (DSS), and interval score.

## Repository structure

The main components of the repository are:

```text
reserbugs-biotime-forecast/
├── analysis/
│   ├── 1_analyze_forecast_availability.py
│   ├── 2_analyze_common_subset_composition.py
│   ├── 3_plot_models_comparison.py
│   ├── 4_plot_risk_heatmap.py
│   ├── 5_compare_t1_distribution_shape_skill.py
│   ├── 6_compare_reservoir_optimized_t1_vs_original.py
│   └── 7_analyze_abiotic_spearman_heatmap.py
│
├── data/
│   └── ...
│
├── figures/
│   └── ...
│
├── results/
│   ├── mean/
│   ├── persistence/
│   ├── random_walk_drift/
│   ├── ar1/
│   ├── auto_arima/
│   ├── tweedie_glm_lag/
│   ├── random_forest/
│   ├── reservoir_biotic/
│   └── reservoir/
│
├── src/
│   ├── models/
│   │   ├── ar1_model.py
│   │   ├── auto_arima_model.py
│   │   ├── biotic_reservoir_model.py
│   │   ├── mean_model.py
│   │   ├── persistence_model.py
│   │   ├── random_forest_quantile_model.py
│   │   ├── random_walk_drift_model.py
│   │   ├── reservoir_full_model.py
│   │   ├── reservoir_model.py
│   │   └── tweedie_glm_lag_model.py
│   │
│   ├── data_pipeline.py
│   ├── forecast_pipeline.py
│   ├── metrics.py
│   ├── prepare_ndvi_subset_reserbugs.py
│   ├── run_pipeline.py
│   └── run_reservoir_grid_test_subset_no_ndvi.py
│
├── environment.yml
└── environment_full.yml
```

## Software environment

The analyses were conducted in Python 3.12.13. Two Conda environment files are provided to facilitate reproducibility:

- `environment.yml`: a portable environment containing the direct dependencies required to reproduce the analyses.
- `environment_full.yml`: a complete snapshot of the software environment used for the study, including transitive dependencies and exact package builds.

For most users, we recommend creating and activating the portable environment with:

```bash
conda env create -f environment.yml
conda activate reserbugs-biotime-forecast
```

The environment includes the main scientific Python packages used in the study, including NumPy, pandas, SciPy, scikit-learn, statsmodels, pmdarima, quantile-forest, Matplotlib, seaborn, ReservoirPy, and reserBUGS.

The `environment_full.yml` file is provided for users who require an exact record of the original software environment used to perform the analyses.

The NDVI retrieval workflow additionally requires NASA Earthdata authentication to access MODIS data.

## Input data

The main forecasting pipeline requires three input files, which should be
placed in the `data/` directory:

```text
data/
├── annual_guild_summary_consecutive_years_long.csv
├── biotime_copernicus_monthly_all_sites.csv
└── forecast_clean.csv
```
These processed input files are available from the accompanying Zenodo archive. After downloading them, place the files in the `data/` directory using the filenames shown above.

### Required input files

**`annual_guild_summary_consecutive_years_long.csv`**

Processed BioTIME abundance data used as the biological input for the
forecasting experiments. The file contains the annual abundance time series
and the study, species, and geographic identifiers required by the pipeline.

**`biotime_copernicus_monthly_all_sites.csv`**

Monthly Copernicus environmental data associated with the BioTIME sampling
locations. The pipeline aggregates these data to annual resolution.
Precipitation (`tp`) is summed across months, whereas temperature (`t2m`),
wind components (`u10`, `v10`), and leaf area index for high and low
vegetation (`lai_hv`, `lai_lv`) are averaged.

**`forecast_clean.csv`**

Reference table defining the set of BioTIME species-location time series
retained for the forecasting experiments after data filtering. This file is
used to ensure that the forecasting pipeline and subsequent model comparisons
operate on the intended set of time series.

### Files generated by the workflow

Additional files are created under `data/` by specific parts of the workflow
and therefore do not need to be provided as initial inputs.

The main forecasting pipeline generates:

```text
data/
└── merged_data.csv
```

which contains the BioTIME abundance data combined with the annually
aggregated environmental predictors.

The NDVI and reservoir hyperparameter-sensitivity workflows additionally
generate files under:

```text
data/reservoir_grid_test/
├── selected_series_100.csv
├── biotime_copernicus_monthly_100series.csv
└── biotime_copernicus_monthly_100series_with_ndvi.csv
```

These files are described in the corresponding workflow sections below.

Users interested only in reproducing the manuscript figures from the stored
model outputs do not need to rerun the complete data-preparation and
forecasting pipeline.

## What the `src/` pipeline does

The forecasting workflow is divided into small modules so that data preparation, model fitting, forecasting, and evaluation remain separate.

### `src/data_pipeline.py`

This module prepares the abundance and environmental data used by the models. It:

1. standardizes BioTIME column names;
2. aggregates monthly environmental data to annual resolution;
3. sums monthly precipitation and averages the remaining environmental variables;
4. merges BioTIME abundance observations with environmental predictors;
5. filters incomplete series and retains series with the required sequence of consecutive years; and
6. can restrict the analysis to the series retained in `data/forecast_clean.csv`.

The main environmental variables used by the forecasting pipeline are precipitation (`tp`), 10-m wind components (`u10`, `v10`), temperature (`t2m`), and high- and low-vegetation leaf area index (`lai_hv`, `lai_lv`).

### `src/forecast_pipeline.py`

This module applies a selected forecasting model independently to each species-location time series.

For each series, the observations are sorted chronologically and the final five years are used as the test set. Earlier observations form the training set. The module then:

1. fits the selected model;
2. generates forecasts for the five-year test period;
3. obtains ensemble trajectories when the model supports probabilistic sampling;
4. uses the median (`q50`) of the predictive distribution as the point forecast;
5. stores forecast quantiles and ensemble-validity information;
6. calculates forecast errors and probabilistic scores; and
7. returns historical data, forecast summaries, and the individual forecast trajectories.

A stable series-specific random seed is constructed from the series identifier so that stochastic forecasting is reproducible.

### `src/metrics.py`

This module calculates the forecast-evaluation quantities used by the pipeline. These include:

- basic absolute and squared errors;
- Type-S error;
- Type-M error;
- Continuous Ranked Probability Score (CRPS);
- Dawid-Sebastiani score (DSS);
- interval score; and
- descriptive characteristics of the predictive distributions used in the forecast-reliability analyses.

### `src/models/`

Each forecasting approach has its own model implementation. `run_pipeline.py` imports these classes and selects one model at a time through a model factory.

The model identifiers used by the pipeline are:

| Pipeline name | Model |
| --- | --- |
| `mean` | Mean |
| `persistence` | Persistence |
| `random_walk_drift` | Random walk with drift |
| `ar1` | AR(1) |
| `auto_arima` | Auto-ARIMA |
| `tweedie_glm_lag` | Tweedie GLM |
| `random_forest` | Quantile Random Forest |
| `reservoir_biotic` | Basic Reservoir |
| `reservoir` | Full Reservoir |

## Running the forecasting pipeline

Run the pipeline from the **repository root** so that paths such as `data/`, `results/`, and `src/` resolve correctly.

The current `run_pipeline.py` is designed to run one model at a time. Open:

```text
src/run_pipeline.py
```

and locate the `MODEL_NAME` block:

```python
# MODEL_NAME = "mean"
# MODEL_NAME = "persistence"
# MODEL_NAME = "random_walk_drift"
# MODEL_NAME = "ar1"
# MODEL_NAME = "auto_arima"
# MODEL_NAME = "random_forest"
MODEL_NAME = "tweedie_glm_lag"
# MODEL_NAME = "reservoir_biotic"
# MODEL_NAME = "reservoir"
```

Leave only the model that you want to run active. For example, to run the Full Reservoir:

```python
# MODEL_NAME = "tweedie_glm_lag"
MODEL_NAME = "reservoir"
```

Then execute:

```bash
python src/run_pipeline.py
```

Repeat this procedure for each model required for the comparison.

### Forecast outputs

For a model called `<model_name>`, the pipeline writes its results to:

```text
results/<model_name>/
```

including:

```text
historical_<model_name>.csv
forecast_<model_name>.csv
forecast_samples_<model_name>.csv
```

`forecast_<model_name>.csv` contains the observed test abundances, point forecasts, predictive quantiles, ensemble-validity information, forecast errors, probabilistic scores, and predictive-distribution diagnostics.

`forecast_samples_<model_name>.csv` contains the individual forecast trajectories used to represent the predictive distribution.

### Important when rerunning models

The current pipeline writes model results in append mode. Before rerunning a model from scratch, remove or archive the existing output files for that model; otherwise the new results may be appended to the previous run.

The pipeline also writes intermediate merged-data files under `data/`. These are study-specific working files used to construct the forecasting dataset.

## NDVI exploratory analysis

NDVI was evaluated separately on a reproducible random subset of 100 time series.

Run:

```bash
python src/prepare_ndvi_subset_reserbugs.py
```

This script:

1. applies the main data filters;
2. reproducibly selects 100 time series using a fixed random seed;
3. extracts the corresponding monthly environmental data;
4. retrieves MODIS NDVI using `reserBUGS`; and
5. saves the NDVI-enriched monthly environmental dataset for the correlation analysis.

The script requires `reserBUGS` and NASA Earthdata authentication for MODIS access.

The resulting data are used by:

```bash
python analysis/7_analyze_abiotic_spearman_heatmap.py
```

to reproduce the Spearman-correlation analysis reported in Supplementary Figure S2.

NDVI is not used as a predictor in the main forecasting comparison.

## Hyperparameter-sensitivity analysis

The repository also contains:

```text
src/run_reservoir_grid_test_subset_no_ndvi.py
```

for the reservoir hyperparameter analysis performed on a random subset of 100 time series.

The manuscript evaluates 108 candidate reservoir configurations per series and selects, for each series, the configuration with the lowest one-year-ahead CRPS as an oracle benchmark. The resulting optimized forecasts are subsequently compared with the default Full Reservoir configuration by the analysis scripts described below.

Because this analysis is substantially more computationally demanding than the main plotting workflow, users interested only in reproducing the manuscript figures can use the stored results supplied with the repository rather than rerunning the full grid search.

## Reproducing the manuscript results

Once the model outputs are available under `results/`, the scripts in `analysis/` reproduce the figures and numerical summaries reported in the Results and Supporting Information.

Run the scripts from the repository root.

### 1. Forecast availability and common comparison subset

```bash
python analysis/1_analyze_forecast_availability.py --min-valid-paths 500
```

This script evaluates forecast availability across models and identifies the common subset of time series used for direct model comparisons.

The `--min-valid-paths 500` option requires at least 500 valid ensemble trajectories whenever the `n_valid_paths` field is available. This ensures that the common comparison subset includes only time series with complete 500-trajectory forecast ensembles across the required forecast horizons.

The script reproduces the forecast-availability and overlap analyses reported in the manuscript and Supporting Information, including Supplementary Figures S3 and S4.

It also creates `common_series_all_models.csv`, which contains the identifiers of the time series retained in the common comparison subset and is used as input by analysis 2.

### 2. Composition of the common subset

```bash
python analysis/2_analyze_common_subset_composition.py
```

This script compares the taxonomic and geographic composition of the full dataset with the common model-comparison subset.

It reproduces the information underlying Supplementary Figures S5 and S6 and prints composition summaries by taxonomic order, study, location, and region.

A GBIF taxonomy cache may be created and reused to avoid repeating taxonomic queries.

### 3. Main model-performance figures

```bash
python analysis/3_plot_models_comparison.py
```

This script performs the principal comparison among forecasting models and calculates Type-M error, Type-M skill, and CRPS skill.

It generates:

```text
figures/models_comparison/
├── figure_1_t_plus_1_error_comparison_vertical.png
├── figure_1_t_plus_1_error_comparison_vertical.pdf
├── figure_2_horizon_prediction_vertical.png
└── figure_2_horizon_prediction_vertical.pdf
```

These correspond to the manuscript analyses of:

- forecasting performance at the one-year-ahead horizon; and
- forecasting performance across the complete one- to five-year prediction horizon.

The script also prints diagnostic information to the console, including the number of series used in the comparison and checks of model-specific performance.

### 4. Forecast-reliability analysis

```bash
python analysis/4_plot_risk_heatmap.py
```

This script evaluates whether properties of the Full Reservoir predictive distribution identify conditions under which AR(1) is more likely to outperform the reservoir forecast.

The analysis uses forecast displacement (`D`) and uncertainty expansion (`U`) and reproduces the reliability analysis presented in Figure 4. Threshold summaries and associated probabilities are printed to the console.

### 5. Predictive-distribution and historical-series diagnostics

```bash
python analysis/5_compare_t1_distribution_shape_skill.py
```

This script tests associations between forecast skill and characteristics of the predictive distributions and historical abundance time series at the one-year-ahead horizon.

The statistical summaries printed by this script provide the analyses reported in the forecast-reliability Supporting Information, including Tables S2 and S3.

### 6. Default versus optimized reservoir

```bash
python analysis/6_compare_reservoir_optimized_t1_vs_original.py
```

This script compares the default Full Reservoir with the series-specific optimized reservoir obtained from the hyperparameter grid search.

It reproduces the comparison presented in Figure 5 and prints the fraction of time series for which optimization improves each performance metric.

### 7. Abiotic predictors and NDVI

```bash
python analysis/7_analyze_abiotic_spearman_heatmap.py
```

This script calculates pairwise Spearman correlations among environmental predictors and, for the 100-series exploratory subset, NDVI.

It reproduces Supplementary Figure S2 and prints the corresponding NDVI correlation summary.

## Recommended reproduction workflow

If the model results are already included in the repository and your goal is to reproduce the manuscript figures and reported numerical summaries, you can start directly with the `analysis/` scripts.

A recommended order is:

```bash
python analysis/1_analyze_forecast_availability.py
python analysis/2_analyze_common_subset_composition.py
python analysis/3_plot_models_comparison.py
python analysis/4_plot_risk_heatmap.py
python analysis/5_compare_t1_distribution_shape_skill.py
python analysis/6_compare_reservoir_optimized_t1_vs_original.py
python analysis/7_analyze_abiotic_spearman_heatmap.py
```

Analyses 1 and 2 should be run in this order because analysis 2 uses the common-series file generated by analysis 1.

If you want to reproduce the forecasting outputs themselves, first run `src/run_pipeline.py` separately for each model and then execute the analysis scripts.

## Mapping between scripts and manuscript outputs

| Script | Main purpose | Manuscript output |
| --- | --- | --- |
| `1_analyze_forecast_availability.py` | Forecast availability and overlap | Supplementary Table S1; Figures S3-S4 |
| `2_analyze_common_subset_composition.py` | Representativeness of common subset | Figures S5-S6 |
| `3_plot_models_comparison.py` | Main forecast-performance comparison | Main performance figures (one-year and horizons 1-5) |
| `4_plot_risk_heatmap.py` | Forecast reliability (`D`, `U`) | Figure 4 |
| `5_compare_t1_distribution_shape_skill.py` | Reliability diagnostics and statistical tests | Tables S2-S3 |
| `6_compare_reservoir_optimized_t1_vs_original.py` | Hyperparameter sensitivity | Figure 5 |
| `7_analyze_abiotic_spearman_heatmap.py` | Abiotic/NDVI correlations | Figure S2 |

The exact figure numbering may change during manuscript revision; the filenames generated by the scripts provide the most stable link between code and output.

## Data notes

The forecasting analysis uses insect abundance time series derived from BioTIME 2.0 and environmental predictors aggregated to annual resolution.

The study retains species-location series satisfying the data-quality criteria described in the manuscript. The final five years of each retained series are reserved for testing, allowing forecast performance to be evaluated from `t+1` through `t+5`.

Some source datasets or remotely retrieved environmental products may be subject to their own licenses or access requirements. Consult the corresponding data providers and the manuscript for provenance and citation information.

## Reproducibility notes

- Run scripts from the repository root.
- Use the supplied `environment.yml` when possible.
- Run `src/run_pipeline.py` once per forecasting model.
- Remove existing per-model output CSVs before rerunning a model from scratch because the current pipeline appends results.
- Keep the stored `results/` directory if your goal is only to reproduce figures and reported statistics.
- Analysis scripts print many of the numerical summaries used in the Results directly to the console.
- Figures are written under `figures/` in PNG and/or PDF format.
- The NDVI and reservoir grid-search workflows are optional, computationally heavier analyses associated with specific supplementary/sensitivity results.

## Associated software and manuscript

The study evaluates the open-source `reserBUGS` ecological forecasting framework, which integrates ecological time series, environmental covariates, reservoir-computing forecasts, probabilistic uncertainty quantification, and forecast evaluation.

Manuscript:

> Mohedano-Muñoz, M. A., Galeano, J., Pastor, J. M., de Aledo, J. G., Bartomeus, I., & Allen-Perkins, A. *reserBUGS: A reservoir computing framework for probabilistic forecasting of ecological abundance time series.*


## Citation

If you use this repository, please cite both the associated manuscript and the archived repository release. Update this section with the final bibliographic reference and DOI after publication.

## License

The source code in this repository is distributed under the BSD 3-Clause License. See the `LICENSE` file for details.

Third-party datasets and externally retrieved environmental data are subject to their respective licenses and terms of use.
