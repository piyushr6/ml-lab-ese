import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor

# Dataset
x, y = make_regression(
    n_samples=100,
    n_features=1,
    noise=10,
    random_state=42
)

# Model
model = RandomForestRegressor(
    n_estimators=50,
    random_state=42
)

model.fit(x, y)

# Smooth line
x_line = np.linspace(
    x.min(),
    x.max(),
    100
).reshape(-1,1)

# Prediction
y_line = model.predict(x_line)

# Plot
plt.scatter(x, y, color='blue')
plt.plot(x_line, y_line, color='red')
plt.title("Random Forest Regression")
plt.show()