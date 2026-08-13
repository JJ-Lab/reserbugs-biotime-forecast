import numpy as np

from models.reservoir_model import ReservoirComputing


class BioticReservoirModel:
    """
    Reservoir-computing ablation model using only biotic information.

    The model removes environmental covariates and uses only lagged abundance
    dynamics. A constant dummy input is supplied because ReservoirComputing
    expects an X matrix.

    Effective input to the reservoir:
        constant + y_{t-1}

    This allows comparison against the full reservoir model:

        full reservoir   = environmental covariates + lagged abundance
        biotic reservoir = lagged abundance only
    """

    def __init__(
        self,
        reservoir_size=2000,
        family="tweedie",
        n_lags=1,
        spectral_radius=0.9,
        input_scaling=0.1,
        leaking_rate=1.0,
        activation="tanh",
        input_connectivity=0.1,
        rc_connectivity=0.1,
        fb_connectivity=0.1,
        seed=42,
        sr_range=(0.85, 1.0),
        lr_range=(0.75, 0.95),
        input_scaling_range=(0.07, 0.13),
        n_jobs=1,
    ):
        self.n_lags = n_lags

        self.sr_range = sr_range
        self.lr_range = lr_range
        self.input_scaling_range = input_scaling_range
        self.n_jobs = n_jobs

        self.rc = ReservoirComputing(
            reservoir_size=reservoir_size,
            spectral_radius=spectral_radius,
            input_scaling=input_scaling,
            leaking_rate=leaking_rate,
            activation=activation,
            input_connectivity=input_connectivity,
            rc_connectivity=rc_connectivity,
            fb_connectivity=fb_connectivity,
            seed=seed,
            family=family,
        )

    def _make_dummy_X(self, n):
        return np.ones((n, 1), dtype=float)

    def fit(self, X_train, y_train, **kwargs):
        y_train = np.asarray(y_train, dtype=float)

        if len(y_train) <= self.n_lags:
            raise ValueError(
                f"BioticReservoirModel requires more than {self.n_lags} observations."
            )

        X_dummy = self._make_dummy_X(len(y_train))

        self.rc.fit(
            X_dummy,
            y_train,
            n_lags=self.n_lags,
        )

        return self

    def predict(self, X_test, Y_init=None, **kwargs):
        if Y_init is None:
            raise ValueError("Y_init is required for BioticReservoirModel.")

        X_dummy = self._make_dummy_X(len(X_test))

        return self.rc.predict(
            X_dummy,
            Y_init=Y_init,
            n_lags=self.n_lags,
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
        **kwargs,
    ):
        if Y_init is None:
            raise ValueError("Y_init is required for BioticReservoirModel.")

        y_train = np.asarray(y_train, dtype=float)

        X_train_dummy = self._make_dummy_X(len(y_train))
        X_test_dummy = self._make_dummy_X(len(X_test))

        preds, stats = self.rc.sample_paths_parallel(
            X_train=X_train_dummy,
            Y_train=y_train,
            X_test=X_test_dummy,
            Y_init=Y_init,
            n_lags=self.n_lags,
            N=N,
            base_seed=base_seed,
            sr_range=self.sr_range,
            lr_range=self.lr_range,
            input_scaling_range=self.input_scaling_range,
            return_stats=return_stats,
            quantiles=quantiles,
            n_jobs=self.n_jobs,
        )

        return preds, stats