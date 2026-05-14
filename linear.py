import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

# Dataset
x, y = make_regression(
    n_samples=100,
    n_features=1,
    noise=10,
    random_state=42
)

# Model
model = LinearRegression()
model.fit(x, y)

# Prediction
y_pred = model.predict(x)

# Plot
plt.scatter(x, y)
plt.plot(x, y_pred, color='red')
plt.title("Linear Regression")
plt.show()