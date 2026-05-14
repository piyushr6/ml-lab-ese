import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# Dataset
iris = load_iris()
x = iris.data
y = iris.target

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42
)

# PCA
model = PCA(n_components=2)

# Transform
x_pca = model.fit_transform(x_train)

# Plot
plt.scatter(
    x_pca[:,0],
    x_pca[:,1],
    c=y_train
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA")
plt.show()