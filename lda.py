import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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

# LDA
model = LinearDiscriminantAnalysis(n_components=2)

# Transform
x_lda = model.fit_transform(x_train, y_train)

# Plot
plt.scatter(
    x_lda[:,0],
    x_lda[:,1],
    c=y_train
)

plt.xlabel("LD1")
plt.ylabel("LD2")
plt.title("LDA")
plt.show()