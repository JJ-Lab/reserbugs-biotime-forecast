import numpy as np


class AR1Model:
    """
    Autoregressive model of order 1 (AR(1)).

    y_t = c + phi * y_{t-1} + epsilon_t
    """

    def __init__(self):
        self.c_ = None
        self.phi_ = None
        self.sigma_ = None
        self.last_y_ = None

    def fit(self, X_train, y_train, **kwargs):
        y = np.asarray(y_train, dtype=float)

        if len(y) < 3:
            raise ValueError("AR1Model requires at least 3 observations.")

        y_lag = y[:-1]
        y_curr = y[1:]

        # OLS estimation
        X = np.column_stack([np.ones_like(y_lag), y_lag])
        beta = np.linalg.lstsq(X, y_curr, rcond=None)[0]

        self.c_ = beta[0]
        self.phi_ = beta[1]

        residuals = y_curr - (self.c_ + self.phi_ * y_lag)

        if len(residuals) > 1:
            self.sigma_ = np.std(residuals, ddof=1)
        else:
            self.sigma_ = 0.0

        self.last_y_ = y[-1]

        return self

    def predict(self, X_test, Y_init=None, **kwargs):
        if self.last_y_ is None:
            raise ValueError("Model must be fitted first.")

        T = len(X_test)
        preds = np.zeros(T)

        y_prev = self.last_y_

        for t in range(T):
            y_prev = self.c_ + self.phi_ * y_prev
            preds[t] = y_prev

        return np.maximum(preds, 0.0)


    @staticmethod
    def _is_valid_path(pred, y_train,
                       explosion_factor=100,
                       min_abs_threshold=1e6):
    
        pred = np.asarray(pred, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
    
        if not np.isfinite(pred).all():
            return False, "non_finite"
    
        train_max = np.nanmax(y_train)
    
        max_allowed = max(
            min_abs_threshold,
            explosion_factor * max(train_max, 1.0)
        )
    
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
        **kwargs
    ):
        if self.last_y_ is None:
            raise ValueError("Model must be fitted first.")
    
        rng = np.random.default_rng(base_seed)
    
        T = len(X_test)
    
        valid_paths = []
        n_valid_paths = 0
        n_diverged_paths = 0
    
        for i in range(N):
    
            path = np.zeros(T)
            y_prev = self.last_y_
    
            for t in range(T):
                noise = rng.normal(0.0, self.sigma_)
                y_prev = self.c_ + self.phi_ * y_prev + noise
                path[t] = y_prev
    
            valid, reason = self._is_valid_path(path, y_train)
    
            if not valid:
                n_diverged_paths += 1
                continue
    
            path = np.maximum(path, 0.0)
    
            valid_paths.append(path)
            n_valid_paths += 1
    
        if n_valid_paths == 0:
            raise ValueError("All AR1 paths exploded")
    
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