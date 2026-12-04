from __future__ import annotations
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.multioutput import MultiOutputRegressor


class PowerFlowGaussianProcess:
    def __init__(self, random_state: int = 42):
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        kernel += WhiteKernel(noise_level=1e-5)
        base = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=random_state,
        )
        self.model = MultiOutputRegressor(base)

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.model.fit(np.asarray(x), np.asarray(y))
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        means = []
        stds = []
        for estimator in self.model.estimators_:
            mean, std = estimator.predict(np.asarray(x), return_std=True)
            means.append(mean)
            stds.append(std)
        return np.column_stack(means), np.column_stack(stds)
