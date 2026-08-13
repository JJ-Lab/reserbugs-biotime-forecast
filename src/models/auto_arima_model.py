import numpy as np
import pmdarima as pm


class AutoARIMAModel:
    """
    Auto-ARIMA baseline.

    Uses automated ARIMA order selection, then simulates N forecast paths
    from the fitted model.
    """

    def __init__(
        self,
        seasonal=False,
        max_p=3,
        max_q=3,
        max_d=2,
        information_criterion="aic",
    ):
        self.seasonal = seasonal
        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        self.information_criterion = information_criterion
        self.model_ = None

    def fit(self, X_train, y_train, **kwargs):
        y = np.asarray(y_train, dtype=float)

        if len(y) < 8:
            raise ValueError("AutoARIMAModel requires at least 8 observations.")

        self.model_ = pm.auto_arima(
            y,
            seasonal=self.seasonal,
            max_p=self.max_p,
            max_q=self.max_q,
            max_d=self.max_d,
            information_criterion=self.information_criterion,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
        )

        return self

    def predict(self, X_test, Y_init=None, **kwargs):
        if self.model_ is None:
            raise ValueError("AutoARIMAModel must be fitted before prediction.")

        T = len(X_test)

        y_pred = self.model_.predict(n_periods=T)

        return np.maximum(y_pred, 0.0)

    @staticmethod
    def _is_valid_path(pred, y_train, explosion_factor=100, min_abs_threshold=1e6):
        pred = np.asarray(pred, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
    
        if not np.isfinite(pred).all():
            return False, "non_finite"
    
        train_max = np.nanmax(y_train)
        max_allowed = max(min_abs_threshold, explosion_factor * max(train_max, 1.0))
    
        if np.nanmax(pred) > max_allowed:
            return False, "exploded"
    
        return True, "ok"

    def sample_paths(
        self,
        X_train,
        y_train,
        X_test,
        Y_init=None,
        N=500,
        base_seed=1234,
        **kwargs,
    ):
        if self.model_ is None:
            raise ValueError("AutoARIMAModel must be fitted before sampling paths.")

        rng = np.random.default_rng(base_seed)
        T = len(X_test)

        valid_paths = []
        n_valid_paths = 0
        n_diverged_paths = 0
        
        for i in range(N):
            seed = int(rng.integers(0, 2**32 - 1))
        
            try:
                path = self.model_.arima_res_.simulate(
                    nsimulations=T,
                    anchor="end",
                    random_state=seed,
                )
        
                valid, reason = self._is_valid_path(path, y_train)
        
                if not valid:
                    n_diverged_paths += 1
                    continue
        
                path = np.maximum(path, 0.0)
        
                valid_paths.append(path)
                n_valid_paths += 1
        
            except Exception:
                n_diverged_paths += 1
                continue

        if n_valid_paths == 0:
            raise ValueError("All AutoARIMA paths failed or exploded.")
        
        preds = np.vstack(valid_paths)

        stats = {
            "mean": preds.mean(axis=0),
            "quantiles": {
                0.05: np.quantile(preds, 0.05, axis=0),
                0.5: np.quantile(preds, 0.5, axis=0),
                0.95: np.quantile(preds, 0.95, axis=0),
            },
            "n_valid_paths": n_valid_paths,
            "n_diverged_paths": n_diverged_paths,
        }

        return preds, stats