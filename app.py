import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=300).fit(iris.data, iris.target)
samples = {
    "Setosa": [5.1, 3.5, 1.4, 0.2],
    "Versicolor": [6.0, 2.9, 4.5, 1.5],
    "Virginica": [6.5, 3.0, 5.8, 2.2],
}

st.title("Iris species predictor")
st.write("Choose a sample or enter your own measurements.")
for column, (species, values) in zip(st.columns(3), samples.items()):
    if column.button(species, width="stretch"):
        st.session_state.update(zip(iris.feature_names, values))

with st.container(border=True):
    columns = st.columns(2)
    measurements = []
    for i, name in enumerate(iris.feature_names):
        st.session_state.setdefault(name, samples["Setosa"][i])
        value = columns[i % 2].number_input(name.capitalize(), min_value=0.0,
                                           step=0.1, format="%.1f", key=name)
        measurements.append(value)

if st.toggle("Live prediction", value=True) or st.button("Predict", type="primary"):
    probabilities = model.predict_proba([measurements])[0]
    st.metric("Predicted species", iris.target_names[probabilities.argmax()].capitalize())
    for name, probability in zip(iris.target_names, probabilities):
        st.progress(float(probability), text=f"{name.capitalize()} · {probability:.1%}")
