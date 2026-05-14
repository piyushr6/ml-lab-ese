import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import TruncatedSVD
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

# SVD
model = TruncatedSVD(n_components=2)

# Transform
x_svd = model.fit_transform(x_train)

# Plot
plt.scatter(
    x_svd[:,0],
    x_svd[:,1],
    c=y_train
)

plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.title("SVD")
plt.show()