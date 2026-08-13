import numpy as np

from sklearn.linear_model import TweedieRegressor
from sklearn.preprocessing import MinMaxScaler


def simulate_tweedie(
    mu,
    power,
    phi,
    rng,
    max_mu=1e6,
    min_phi=1e-3,
    max_lambda=1e5,
):
    """
    Safe Tweedie compound Poisson-Gamma simulation.

    Valid for 1 < power < 2.
    """

    if not (1 < power < 2):
        raise ValueError("This Tweedie simulator requires 1 < power < 2.")

    mu = float(mu)
    phi = float(phi)

    if not np.isfinite(mu):
        mu = max_mu

    if not np.isfinite(phi):
        phi = min_phi

    mu = np.clip(mu, 1e-12, max_mu)
    phi = max(phi, min_phi)

    lam = mu ** (2 - power) / (phi * (2 - power))

    if not np.isfinite(lam):
        lam = max_lambda

    lam = min(lam, max_lambda)

    shape = (2 - power) / (power - 1)
    scale = phi * (power - 1) * mu ** (power - 1)

    n_events = rng.poisson(lam)

    if n_events == 0:
        return 0.0

    return rng.gamma(
        shape=shape,
        scale=scale,
        size=n_events
    ).sum()


class TweedieGLMLagModel:
    """
    Tweedie GLM with log link and lagged abundance.

    This is the non-reservoir baseline:

        covariates + y_{t-1} -> Tweedie GLM

    It uses the same response distribution and link function as the
    reservoir readout model, but without the reservoir transformation.
    """

    def __init__(
        self,
        power=1.5,
        alpha=1e-4,
        max_iter=10000,
        n_lags=1,
    ):
        self.power = power
        self.alpha = alpha
        self.max_iter = max_iter
        self.n_lags = n_lags

        self.scaler_X = None
        self.model = None
        self.phi_ = None

    def _augment_with_lags(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=float).ravel()

        if len(y) <= self.n_lags:
            raise ValueError(
                f"Need more than {self.n_lags} observations to create lagged features."
            )

        rows = []

        for t in range(self.n_lags, len(y)):
            row = np.hstack([
                X[t],
                y[t - self.n_lags:t][::-1],
            ])
            rows.append(row)

        X_aug = np.asarray(rows)
        y_aug = y[self.n_lags:]

        return X_aug, y_aug

    def fit(self, X_train, y_train, **kwargs):
        X_aug, y_aug = self._augment_with_lags(X_train, y_train)

        if np.any(y_aug < 0):
            raise ValueError("Tweedie GLM requires y >= 0.")

        self.scaler_X = MinMaxScaler()
        X_scaled = self.scaler_X.fit_transform(X_aug)

        self.model = TweedieRegressor(
            power=self.power,
            link="log",
            alpha=self.alpha,
            max_iter=self.max_iter,
        )

        self.model.fit(X_scaled, y_aug)

        fitted = self.model.predict(X_scaled)
        fitted = np.maximum(fitted, 1e-12)

        # Estimate Tweedie dispersion using Pearson residuals:
        # Var(Y) = phi * mu^power
        resid_pearson = (y_aug - fitted) / np.sqrt(
            np.maximum(fitted ** self.power, 1e-12)
        )

        df_resid = max(len(y_aug) - X_scaled.shape[1], 1)
        self.phi_ = np.sum(resid_pearson ** 2) / df_resid
        self.phi_ = max(float(self.phi_), 1e-9)

        return self

    def predict(self, X_test, Y_init=None, **kwargs):
        if self.model is None:
            raise ValueError("Model must be fitted before prediction.")

        if Y_init is None:
            raise ValueError("Y_init is required for lagged prediction.")

        X_test = np.asarray(X_test)
        y_hist = list(np.asarray(Y_init, dtype=float).ravel()[-self.n_lags:])

        if len(y_hist) < self.n_lags:
            raise ValueError("Y_init does not contain enough lagged values.")

        preds = []

        for t in range(len(X_test)):
            row = np.hstack([
                X_test[t],
                y_hist[::-1],
            ])

            row_scaled = self.scaler_X.transform(row.reshape(1, -1))
            y_pred = self.model.predict(row_scaled)[0]
            y_pred = max(0.0, y_pred)

            preds.append(y_pred)
            y_hist = (y_hist + [y_pred])[-self.n_lags:]

        return np.asarray(preds)
        
    def _bad_mu(self, value, max_value=1e5):
        return (
            not np.isfinite(value)
            or value <= 0
            or value > max_value
        )
    
    
    def _bad_y(self, value, max_value=1e5):
        return (
            not np.isfinite(value)
            or value < 0
            or value > max_value
        )
    
    
    def sample_paths(
        self,
        X_train,
        y_train,
        X_test,
        Y_init=None,
        N=500,
        base_seed=1234,
        return_stats=True,
        quantiles=(0.05, 0.5, 0.95),
        max_mu_allowed=1e5,
        min_valid_paths=50,
        **kwargs,
    ):
        if self.model is None:
            raise ValueError("Model must be fitted before sampling paths.")
    
        if self.phi_ is None:
            raise ValueError("Dispersion phi_ is missing. Fit the model first.")
    
        if Y_init is None:
            raise ValueError("Y_init is required for lagged prediction.")
    
        rng = np.random.default_rng(base_seed)
    
        X_test = np.asarray(X_test)
        T = len(X_test)
    
        preds = np.full((N, T), np.nan, dtype=float)
        n_diverged = 0
    
        for i in range(N):
            y_hist = list(np.asarray(Y_init, dtype=float).ravel()[-self.n_lags:])
    
            if len(y_hist) < self.n_lags:
                raise ValueError("Y_init does not contain enough lagged values.")
    
            path_failed = False
    
            for t in range(T):
                row = np.hstack([
                    X_test[t],
                    y_hist[::-1],
                ])
    
                row_scaled = self.scaler_X.transform(row.reshape(1, -1))
                mu = self.model.predict(row_scaled)[0]
    
                # 1. Detect explosion
                if self._bad_mu(mu, max_value=max_mu_allowed):
                    path_failed = True
                    break
    
                try:
                    y_pred = simulate_tweedie(
                        mu=mu,
                        power=self.power,
                        phi=self.phi_,
                        rng=rng,
                    )
                except Exception:
                    path_failed = True
                    break
    
                # 2. Detect bad simulated value
                if self._bad_y(y_pred, max_value=max_mu_allowed):
                    path_failed = True
                    break
    
                y_pred = max(0.0, y_pred)
    
                preds[i, t] = y_pred
                y_hist = (y_hist + [y_pred])[-self.n_lags:]
    
            # 3. Invalidate full path
            if path_failed:
                preds[i, :] = np.nan
                n_diverged += 1
    
        valid_mask = ~np.isnan(preds).any(axis=1)
        preds_valid = preds[valid_mask]
    
        # 4. If all / too many paths fail, discard the series
        if preds_valid.shape[0] < min_valid_paths:
            raise ValueError(
                f"Tweedie forecast diverged: "
                f"{preds_valid.shape[0]}/{N} valid paths "
                f"(minimum required: {min_valid_paths})."
            )
    
        stats = {
            "mean": np.mean(preds_valid, axis=0),
            "quantiles": {
                float(q): np.quantile(preds_valid, q, axis=0)
                for q in quantiles
            },
            "n_valid_paths": preds_valid.shape[0],
            "n_diverged_paths": n_diverged,
        }
    
        return preds_valid, stats