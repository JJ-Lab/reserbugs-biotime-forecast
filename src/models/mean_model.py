import numpy as np
import hashlib

def stable_seed(series_id, base_seed=1234):
    h = hashlib.md5(series_id.encode()).hexdigest()
    return base_seed + int(h[:8], 16)

class MeanModel:
    
    def __init__(self):
        self.mu_ = None
        self.sigma_ = None

    def fit(self, X_train, y_train, **kwargs):
        y_train = np.asarray(y_train, dtype=float)
        self.mu_ = np.mean(y_train)
        self.sigma_ = np.std(y_train, ddof=1)
        return self

    def sample_paths(self, X_train, y_train, X_test, Y_init=None, N=500, base_seed=1234, **kwargs):
        rng = np.random.default_rng(base_seed)
        T = len(X_test)
    
        preds = rng.normal(
            loc=self.mu_,
            scale=self.sigma_,
            size=(N, T)
        )

        preds = np.maximum(preds, 0)

        n_valid_paths = len(preds)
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