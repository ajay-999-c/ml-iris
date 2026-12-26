import pickle
from pathlib import Path

import streamlit as st


@st.cache_resource
def load_model():
    with Path(__file__).with_name("model.pkl").open("rb") as file:
        return pickle.load(file)


features = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
samples = {
    "Setosa": [5.1, 3.5, 1.4, 0.2],
    "Versicolor": [6.0, 2.9, 4.5, 1.5],
    "Virginica": [6.5, 3.0, 5.8, 2.2],
}

st.title("Iris species predictor")
st.write("Choose a sample or enter your own measurements.")
for column, (species, values) in zip(st.columns(3), samples.items()):
    if column.button(species, width="stretch"):
        st.session_state.update(zip(features, values))

with st.container(border=True):
    columns = st.columns(2)
    measurements = []
    for i, name in enumerate(features):
        st.session_state.setdefault(name, samples["Setosa"][i])
        value = columns[i % 2].number_input(name.capitalize(), min_value=0.0,
                                           step=0.1, format="%.1f", key=name)
        measurements.append(value)

if st.toggle("Live prediction", value=True) or st.button("Predict", type="primary"):
    model = load_model()
    probabilities = model.predict_proba([measurements])[0]
    st.metric("Predicted species", model.classes_[probabilities.argmax()].capitalize())
    for name, probability in zip(model.classes_, probabilities):
        st.progress(float(probability), text=f"{name.capitalize()} · {probability:.1%}")
