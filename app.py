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

st.set_page_config(page_title="Iris predictor", page_icon="🪻", layout="wide")
st.html("""
<style>
.block-container {max-width: 1120px; padding-top: 4rem;}
.iris-header {background: #233e38; color: white; padding: 24px 30px;
              border-radius: 18px; margin-bottom: 12px;}
.iris-header strong {font: bold clamp(28px, 4vw, 44px) Georgia, serif;}
.iris-result {border-radius: 14px; padding: 20px; color: white;}
.iris-result strong {display: block; font-size: 32px;}
</style>
<div class="iris-header"><strong>🪻 Iris species predictor</strong><br>
Choose a sample or enter your own measurements in centimeters.</div>
""")

colors = {"Setosa": "#146653", "Versicolor": "#2458a6", "Virginica": "#70429b"}
inputs, results = st.columns([1.2, 1], gap="large")
with inputs:
    st.subheader("Flower measurements")
    for column, (species, values) in zip(st.columns(3), samples.items()):
        if column.button(species, width="stretch"):
            st.session_state.update(zip(features, values))

    with st.container(border=True):
        columns = st.columns(2)
        measurements = []
        for i, name in enumerate(features):
            st.session_state.setdefault(name, samples["Setosa"][i])
            value = columns[i % 2].number_input(
                name.capitalize(), min_value=0.0, step=0.1, format="%.1f", key=name
            )
            measurements.append(value)

    live = st.toggle("Live prediction", value=True)
    predict = live or st.button("Predict", type="primary", width="stretch")

with results:
    st.subheader("Prediction")
    if predict:
        model = load_model()
        probabilities = model.predict_proba([measurements])[0]
        winner = model.classes_[probabilities.argmax()].capitalize()
        st.html(f"""<div class="iris-result" style="background:{colors[winner]}">
            Predicted species<strong>{winner}</strong>
            {probabilities.max():.1%} model probability</div>""")
        for label, probability in zip(model.classes_, probabilities):
            name = label.capitalize()
            st.html(f"""<div style="display:flex;justify-content:space-between">
                <b>{name}</b><span>{probability:.1%}</span></div>
                <div style="background:#8883;border-radius:8px">
                <div style="height:10px;border-radius:8px;background:{colors[name]};
                width:{probability:.2%}"></div></div>""")
    else:
        st.info("Click Predict to see the species and probabilities.")
