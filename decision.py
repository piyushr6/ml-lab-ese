import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

# Dataset
iris = load_iris()
x = iris.data
y = iris.target

# Model
model = DecisionTreeClassifier(max_depth=3)
model.fit(x, y)

# Plot tree
plt.figure(figsize=(10,6))
plot_tree(
    model,
    filled=True
)

plt.title("Decision Tree")
plt.show()