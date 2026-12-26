import pickle
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=300).fit(iris.data, iris.target_names[iris.target])

with Path(__file__).with_name("model.pkl").open("wb") as file:
    pickle.dump(model, file)
