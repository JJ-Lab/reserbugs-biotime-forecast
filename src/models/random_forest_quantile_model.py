import numpy as np
import pandas as pd

try:
    from quantile_forest import RandomForestQuantileRegressor
except ImportError as e:
    raise ImportError(
        "Install quantile-forest first:\n\n"
        "    pip install quantile-forest\n"
    ) from e


class RandomForestQuantileModel:
    def __init__(
        self,
        n_estimators=500,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=1234,
        n_jobs=-1,
        lag_col="ABUNDANCE_lag1",
        min_train_obs=5,
        clip_min=0.0,
        clip_max=1e6,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.lag_col = lag_col
        self.min_train_obs = min_train_obs
        self.clip_min = clip_min
        self.clip_max = clip_max

        self.model = RandomForestQuantileRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        self.feature_columns_ = None

    def fit(self, X_train, y_train):
        X_raw = self._prepare_X_df(X_train, fit=True)
    
        X_aug, y_aug = self._augment_with_lags(
            X_raw,
            y_train,
            n_lags=1,
        )
    
        self.feature_columns_ = list(X_aug.columns)
    
        X = X_aug.to_numpy(dtype=float)
        y = np.asarray(y_aug, dtype=float).ravel()
    
        valid = (
            np.isfinite(y)
            & np.all(np.isfinite(X), axis=1)
        )
    
        if valid.sum() < self.min_train_obs:
            raise ValueError(
                f"RandomForestQuantileModel requires at least "
                f"{self.min_train_obs} valid observations."
            )
    
        self.model.fit(X[valid], y[valid])
        return self

    def _augment_with_lags(self, X, y, n_lags=1):
        X_df = X.copy()
        y_arr = np.asarray(y, dtype=float).ravel()
    
        rows = []
    
        for t in range(n_lags, len(y_arr)):
            row = X_df.iloc[t].copy()
            row[self.lag_col] = y_arr[t - 1]
            rows.append(row)
    
        X_aug = pd.DataFrame(rows).reset_index(drop=True)
        y_aug = y_arr[n_lags:]
    
        return X_aug, y_aug
    
    
    def predict(self, X_test, Y_init=None):
        preds, stats = self.sample_paths(
            X_train=None,
            y_train=None,
            X_test=X_test,
            Y_init=Y_init,
            N=1,
            base_seed=self.random_state,
        )

        return stats["quantiles"][0.5]

    def predict_quantiles(self, X_test, Y_init=None, quantiles=(0.05, 0.5, 0.95)):
        preds, _ = self.sample_paths(
            X_train=None,
            y_train=None,
            X_test=X_test,
            Y_init=Y_init,
            N=500,
            base_seed=self.random_state,
        )

        return {
            q: np.quantile(preds, q, axis=0)
            for q in quantiles
        }

    def sample_paths(
        self,
        X_train,
        y_train,
        X_test,
        Y_init=None,
        N=500,
        base_seed=1234,
    ):
        X_test_df = self._prepare_X_df(X_test, fit=False)

        if self.lag_col not in X_test_df.columns:
            X_test_df[self.lag_col] = np.nan
        
        X_test_df = X_test_df[self.feature_columns_]

        y_prev0 = self._get_initial_lag(Y_init, X_test_df)

        rng = np.random.default_rng(base_seed)
        horizon = len(X_test_df)

        preds = np.zeros((N, horizon), dtype=float)

        for i in range(N):
            y_prev = y_prev0

            for h in range(horizon):
                x_h = X_test_df.iloc[[h]].copy()
                x_h.loc[:, self.lag_col] = y_prev

                q = float(rng.uniform(0.01, 0.99))

                y_h = self.model.predict(
                    x_h.to_numpy(dtype=float),
                    quantiles=q,
                )

                y_h = float(np.asarray(y_h).ravel()[0])
                y_h = np.clip(y_h, self.clip_min, self.clip_max)

                preds[i, h] = y_h
                y_prev = y_h

        n_valid_paths = preds.shape[0]
        n_diverged_paths = 0
        
        stats = {
            "mean": np.mean(preds, axis=0),
            "quantiles": {
                0.05: np.quantile(preds, 0.05, axis=0),
                0.5: np.quantile(preds, 0.50, axis=0),
                0.50: np.quantile(preds, 0.50, axis=0),
                0.95: np.quantile(preds, 0.95, axis=0),
            },
            "n_valid_paths": n_valid_paths,
            "n_diverged_paths": n_diverged_paths,
        }

        return preds, stats

    def _prepare_X_df(self, X, fit=False):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        X = X.copy()

        if fit:
            self.feature_columns_ = list(X.columns)
        else:
            if self.feature_columns_ is None:
                raise RuntimeError("Model must be fitted before prediction.")

            missing = set(self.feature_columns_) - set(X.columns)

            if self.lag_col in missing:
                missing.remove(self.lag_col)
            
            if missing:
                raise ValueError(f"Missing columns in X: {missing}")

            available_cols = [c for c in self.feature_columns_ if c in X.columns]
            X = X[available_cols]

        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        if X.isna().any().any():
            bad_cols = X.columns[X.isna().any()].tolist()
            raise ValueError(f"Input X contains NaN values in columns: {bad_cols}")

        return X

    def _get_initial_lag(self, Y_init, X_test_df):
        if Y_init is not None:
            y0 = np.asarray(Y_init, dtype=float).ravel()
            if y0.size > 0 and np.isfinite(y0[-1]):
                return float(y0[-1])

        y0 = float(X_test_df.iloc[0][self.lag_col])

        if not np.isfinite(y0):
            raise ValueError("Could not determine initial lag value.")

        return y0