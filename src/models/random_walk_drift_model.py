import numpy as np


class RandomWalkDriftModel:
    """
    Random walk with drift.

    Forecast:
        y_hat_{t+h} = y_t + h * d

    where d is the average interannual change in the training data.
    """

    def __init__(self):
        self.last_y_ = None
        self.drift_ = None
        self.sigma_ = None

    def fit(self, X_train, y_train, **kwargs):
        y_train = np.asarray(y_train, dtype=float)

        if len(y_train) < 2:
            raise ValueError("RandomWalkDriftModel requires at least 2 training observations.")

        diffs = np.diff(y_train)

        self.last_y_ = y_train[-1]
        self.drift_ = np.mean(diffs)

        # Innovation noise around the drift
        residual_diffs = diffs - self.drift_

        if len(residual_diffs) > 1:
            self.sigma_ = np.std(residual_diffs, ddof=1)
        else:
            self.sigma_ = 0.0

        return self

    def predict(self, X_test, Y_init=None, **kwargs):
        if self.last_y_ is None:
            raise ValueError("Model must be fitted before prediction.")

        T = len(X_test)
        horizons = np.arange(1, T + 1)

        y_pred = self.last_y_ + horizons * self.drift_

        return np.maximum(y_pred, 0.0)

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
        if self.last_y_ is None:
            raise ValueError("Model must be fitted before sampling paths.")

        rng = np.random.default_rng(base_seed)

        T = len(X_test)
        horizons = np.arange(1, T + 1)

        deterministic_path = self.last_y_ + horizons * self.drift_

        innovations = rng.normal(
            loc=0.0,
            scale=self.sigma_,
            size=(N, T)
        )

        preds = deterministic_path[None, :] + np.cumsum(innovations, axis=1)

        # Abundance cannot be negative
        preds = np.maximum(preds, 0.0)

        n_valid_paths = preds.shape[0]
        n_diverged_paths = 0
        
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