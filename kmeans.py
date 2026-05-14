import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Dataset
x, y = make_blobs(
    n_samples=200,
    centers=3,
    random_state=42
)

# Model
model = KMeans(
    n_clusters=3,
    random_state=42
)

# Train
model.fit(x)
labels = model.labels_
centroids = model.cluster_centers_

# Plot
plt.scatter(
    x[:,0],
    x[:,1],
    c=labels
)

# Centroids
plt.scatter(
    centroids[:,0],
    centroids[:,1],
    color='red',
    marker='x',
    s=200
)

plt.title("K-Means Clustering")
plt.show()