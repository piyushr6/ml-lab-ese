import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# Dataset
x, y = make_blobs(
    n_samples=200,
    centers=2,
    random_state=42
)

# Model
model = GaussianMixture(
    n_components=2,
    random_state=42
)

# Train
model.fit(x)

# Predict labels
labels = model.predict(x)

# Means
means = model.means_

# Plot
plt.scatter(
    x[:,0],
    x[:,1],
    c=labels
)

# Plot means
plt.scatter(
    means[:,0],
    means[:,1],
    color='red',
    marker='x',
    s=200
)

plt.title("EM Algorithm (GMM)")
plt.show()