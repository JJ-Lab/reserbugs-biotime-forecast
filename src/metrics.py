import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, entropy, normaltest
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

def compute_distribution_shape_metrics(preds, eps=1e-12):
    preds = np.asarray(preds, dtype=float)
    rows = []

    for t in range(preds.shape[1]):
        x = preds[:, t]
        x = x[np.isfinite(x)]

        if len(x) < 5:
            rows.append({})
            continue

        q01, q05, q10, q25, q50, q75, q90, q95, q99 = np.quantile(
            x, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )

        mean = np.mean(x)
        std = np.std(x, ddof=1)
        iqr = q75 - q25
        pi50 = q75 - q25
        pi80 = q90 - q10
        pi90 = q95 - q05
        pi98 = q99 - q01

        mad = np.median(np.abs(x - q50))
        cv = std / (abs(mean) + eps)

        out_low = q25 - 1.5 * iqr
        out_high = q75 + 1.5 * iqr
        outlier_rate = np.mean((x < out_low) | (x > out_high))

        # tail / concentration ratios
        pi90_pi50 = pi90 / (pi50 + eps)
        pi98_pi50 = pi98 / (pi50 + eps)
        mad_std_ratio = mad / (std + eps)

        # asymmetry
        quantile_skew = (q95 + q05 - 2 * q50) / (pi90 + eps)

        # histogram entropy
        x_hist = x[np.isfinite(x)].copy()

        if len(x_hist) >= 10:
            lo, hi = np.quantile(x_hist, [0.01, 0.99])
            x_hist = x_hist[(x_hist >= lo) & (x_hist <= hi)]
        
        if len(x_hist) >= 5:
            hist_entropy = np.nan
            hist_entropy_norm = np.nan
        
            if (
                np.isfinite(x_hist).all()
                and len(np.unique(x_hist)) > 1
                and np.nanmax(x_hist) > np.nanmin(x_hist)
            ):
                try:
                    n_bins = min(50, max(5, int(np.sqrt(len(x_hist)))))
                    hist, edges = np.histogram(x_hist, bins=n_bins, density=False)
                    p = hist / (hist.sum() + eps)
                    hist_entropy = entropy(p + eps)
                    hist_entropy_norm = hist_entropy / np.log(len(p) + eps)
                except ValueError:
                    pass
        else:
            hist_entropy = np.nan
            hist_entropy_norm = np.nan

        # KDE modes
        n_modes = np.nan
        kde_entropy = np.nan
        
        x_kde = x[np.isfinite(x)].copy()
        
        if len(x_kde) >= 10:
            lo, hi = np.quantile(x_kde, [0.01, 0.99])
            x_kde = x_kde[(x_kde >= lo) & (x_kde <= hi)]
        
        if (
            len(x_kde) >= 10
            and len(np.unique(x_kde)) > 5
            and np.std(x_kde) > eps
            and np.isfinite(x_kde).all()
        ):
            try:
                grid = np.linspace(x_kde.min(), x_kde.max(), 512)
        
                dens = gaussian_kde(x_kde)(grid)
        
                if np.isfinite(dens).all() and dens.max() > eps:
                    peaks, _ = find_peaks(
                        dens,
                        prominence=0.05 * dens.max()
                    )
                    n_modes = len(peaks)
        
                    area = np.trapz(dens, grid)
                    if np.isfinite(area) and area > eps:
                        dens = dens / area
                        kde_entropy = -np.trapz(
                            dens * np.log(dens + eps),
                            grid
                        )
        
            except Exception:
                pass

        # normality proxy
        if len(x) < 20 or std < 1e-8 or np.ptp(x) < 1e-8:
            normaltest_p = np.nan
        else:
            try:
                normaltest_p = normaltest(x).pvalue
            except Exception:
                normaltest_p = np.nan

        # robust skewness / kurtosis
        if len(np.unique(x)) <= 1 or std < 1e-8 or np.ptp(x) < 1e-8:
            dist_skew = np.nan
            dist_kurtosis_excess = np.nan
        else:
            try:
                dist_skew = skew(x, bias=False)
            except Exception:
                dist_skew = np.nan
        
            try:
                dist_kurtosis_excess = kurtosis(x, fisher=True, bias=False)
            except Exception:
                dist_kurtosis_excess = np.nan

        rows.append({
            "dist_mean": mean,
            "dist_std": std,
            "dist_cv": cv,

            "dist_q01": q01,
            "dist_q05": q05,
            "dist_q10": q10,
            "dist_q25": q25,
            "dist_q50": q50,
            "dist_q75": q75,
            "dist_q90": q90,
            "dist_q95": q95,
            "dist_q99": q99,

            "dist_pi50": pi50,
            "dist_pi80": pi80,
            "dist_pi90": pi90,
            "dist_pi98": pi98,

            "dist_iqr": iqr,
            "dist_mad": mad,
            "dist_pi90_pi50": pi90_pi50,
            "dist_pi98_pi50": pi98_pi50,
            "dist_mad_std_ratio": mad_std_ratio,

            "dist_skew": dist_skew,
            "dist_quantile_skew": quantile_skew,
            "dist_kurtosis_excess": dist_kurtosis_excess,

            "dist_outlier_rate_iqr": outlier_rate,
            "dist_hist_entropy": hist_entropy,
            "dist_hist_entropy_norm": hist_entropy_norm,
            "dist_kde_entropy": kde_entropy,

            "dist_n_modes_kde": n_modes,
            "dist_normaltest_p": normaltest_p,
        })

    return pd.DataFrame(rows)

def compute_basic_errors(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return pd.DataFrame({
        "absolute_error": np.abs(y_true - y_pred),
        "squared_error": (y_true - y_pred) ** 2,
        "rmse_step": np.sqrt((y_true - y_pred) ** 2),
    })


def type_s_error_curve(y_gt_ext, preds_ext, baseline="diff", eps=1e-10):
    y = np.asarray(y_gt_ext, dtype=float)
    P = np.asarray(preds_ext, dtype=float)

    if baseline == "diff":
        true_eff = y[1:] - y[:-1]
        pred_eff = P[:, 1:] - P[:, :-1]
    elif baseline == "level":
        true_eff = y[1:] - y[0]
        pred_eff = P[:, 1:] - P[:, [0]]
    else:
        raise ValueError("baseline must be 'diff' or 'level'")

    def sgn(a):
        out = np.zeros_like(a, dtype=int)
        out[a > eps] = 1
        out[a < -eps] = -1
        return out

    s_true = sgn(true_eff)
    s_pred = sgn(pred_eff)

    valid = s_true != 0
    mismatches = s_pred != s_true[None, :]
    mismatches[:, ~valid] = False

    type_s = mismatches.mean(axis=0)
    type_s[~valid] = np.nan

    return type_s


def _crps(y, samples):
    samples = np.asarray(samples, dtype=float)
    n = samples.size

    sx = np.mean(np.abs(samples - y))

    s_sorted = np.sort(samples)
    i = np.arange(1, n + 1)
    exx = (2.0 / (n * n)) * np.sum((2 * i - n - 1) * s_sorted)

    return sx - 0.5 * exx


def scoring_rules_from_paths(preds, y_true, alpha=0.05):
    preds = np.asarray(preds, dtype=float)
    y_true = np.asarray(y_true, dtype=float)

    rows = []

    for t in range(preds.shape[1]):
        samples = preds[:, t]
        samples = samples[np.isfinite(samples)]

        if len(samples) < 5:
            rows.append({
                "CRPS": np.nan,
                "DSS": np.nan,
                "IntervalScore": np.nan,
            })
            continue
        
        y_obs = y_true[t]

        crps = _crps(y_obs, samples)

        mu = samples.mean()
        sigma2 = samples.var(ddof=1)
        sigma2 = max(sigma2, 1e-12)

        dss = ((y_obs - mu) ** 2) / sigma2 + np.log(sigma2)

        lower = np.quantile(samples, alpha / 2)
        upper = np.quantile(samples, 1 - alpha / 2)

        interval_score = upper - lower

        if y_obs < lower:
            interval_score += (2 / alpha) * (lower - y_obs)
        elif y_obs > upper:
            interval_score += (2 / alpha) * (y_obs - upper)

        rows.append({
            "CRPS": crps,
            "DSS": dss,
            "IntervalScore": interval_score,
        })

    return pd.DataFrame(rows)


def compute_ensemble_metrics(preds, y_test, y_train):
    preds = np.asarray(preds, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    last_y = float(y_train[-1])

    y_gt_ext = np.concatenate(([last_y], y_test))
    preds_ext = np.concatenate(
        [np.full((preds.shape[0], 1), last_y), preds],
        axis=1
    )

    type_s = type_s_error_curve(
        y_gt_ext=y_gt_ext,
        preds_ext=preds_ext,
        baseline="diff"
    )

    eps = 1
    type_m = np.abs(np.log10((preds + eps) / (y_test + eps)))
    type_m[~np.isfinite(type_m)] = np.nan

    scores = scoring_rules_from_paths(preds, y_test)

    return pd.DataFrame({
        "mean_type_s_error": type_s,
        "type_m_mean": np.nanmean(type_m, axis=0),
        "type_m_median": np.nanmedian(type_m, axis=0),
        "type_m_q05": np.nanquantile(type_m, 0.05, axis=0),
        "type_m_q95": np.nanquantile(type_m, 0.95, axis=0),
        "CRPS": scores["CRPS"].values,
        "DSS": scores["DSS"].values,
        "IntervalScore": scores["IntervalScore"].values,
    })