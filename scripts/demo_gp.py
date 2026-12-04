import numpy as np
from sklearn.model_selection import train_test_split

from safe_grid_rl.powerflow_gp import PowerFlowGaussianProcess


rng = np.random.default_rng(42)
x = rng.uniform(0.65, 1.35, (300, 10))
y = 1.03 - 0.09 * x.mean(axis=1, keepdims=True)
y = np.repeat(y, 10, axis=1) + rng.normal(0, 0.003, (300, 10))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=42
)
gp = PowerFlowGaussianProcess().fit(x_train, y_train)
prediction, uncertainty = gp.predict(x_test)
mse = np.mean((prediction - y_test) ** 2)
mae = np.mean(np.abs(prediction - y_test))
print({"mse": mse, "mae": mae, "mean_std": float(uncertainty.mean())})
