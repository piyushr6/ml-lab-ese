import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# Dataset
iris = load_iris()
x = iris.data
y = iris.target

# Use only 2 classes
x = x[y != 2]
y = y[y != 2]

# Model
model = SVC(kernel='linear')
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

# Support vectors
plt.scatter(
    model.support_vectors_[:,0],
    model.support_vectors_[:,1],
    s=200,
    facecolors='none',
    edgecolors='black'
)

plt.title("Linear SVM")
plt.show()