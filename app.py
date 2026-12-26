import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=300).fit(iris.data, iris.target)

st.title("Iris species predictor")
st.write("Enter the flower measurements and click Predict.")

with st.form("iris"):
    measurements = [
        st.number_input(name.capitalize(), min_value=0.0, value=value, step=0.1, format="%.1f")
        for name, value in zip(iris.feature_names, [5.1, 3.5, 1.4, 0.2])
    ]
    if st.form_submit_button("Predict", type="primary"):
        species = model.predict([measurements])[0]
        st.metric("Predicted species", iris.target_names[species].capitalize())
