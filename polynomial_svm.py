import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# Dataset
iris = load_iris()
x = iris.data
y = iris.target

# Model
model = SVC(kernel='poly', degree=3)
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

plt.title("Polynomial SVM")
plt.show()