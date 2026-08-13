import numpy as np


class PersistenceModel:
    """
    Naive persistence model.

    Forecast:
        y_hat_{t+h} = last observed training value
    """

    def __init__(self):
        self.last_y_ = None
        self.sigma_ = None

    def fit(self, X_train, y_train, **kwargs):
        y_train = np.asarray(y_train, dtype=float)

        self.last_y_ = y_train[-1]

        # Estimate innovation scale from training first differences
        diffs = np.diff(y_train)

        if len(diffs) > 1:
            self.sigma_ = np.std(diffs, ddof=1)
        else:
            self.sigma_ = 0.0

        return self

    def predict(self, X_test, Y_init=None, **kwargs):
        if self.last_y_ is None:
            raise ValueError("PersistenceModel must be fitted before prediction.")

        return np.full(len(X_test), self.last_y_)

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
            raise ValueError("PersistenceModel must be fitted before sampling paths.")

        rng = np.random.default_rng(base_seed)

        T = len(X_test)

        # Random-walk innovations
        innovations = rng.normal(
            loc=0.0,
            scale=self.sigma_,
            size=(N, T)
        )

        preds = self.last_y_ + np.cumsum(innovations, axis=1)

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