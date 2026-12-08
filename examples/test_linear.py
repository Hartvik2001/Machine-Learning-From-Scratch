import numpy as np
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error

from ml_framework.models.linear_regression import LinearRegression

X, y = make_regression(
    n_samples=100,
    n_features=1,
    noise=20,
    random_state=42
)

model = LinearRegression()

model.fit(X, y)

predictions = model.predict(X)

mse = mean_squared_error(y, predictions)

print("MSE:", mse)
print("Predictions:", predictions[:5])