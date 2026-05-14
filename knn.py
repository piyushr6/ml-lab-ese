import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

# Dataset
iris = load_iris()
x = iris.data
y = iris.target

# Model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(x, y)

# Prediction
y_pred = model.predict(x)

# Classification report
print(classification_report(y, y_pred))

# Plot using first 2 features
plt.scatter(
    x[:,0],
    x[:,1],
    c=y
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("KNN")
plt.show()