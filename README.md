# Iris species predictor

Choose a sample or edit measurements for a live prediction. Turn off live prediction to use the **Predict** button. The app loads the included `model.pkl` on the first prediction and reuses it.

## Run locally with Python 3.13

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain logistic regression on the built-in Iris dataset, run `python train.py` and restart Streamlit. Only load pickle files you trust.

## Deploy to Render

1. Push this folder, including `model.pkl`, to a GitHub repository with render.yaml at the repository root.
2. In the Render dashboard, choose **New → Blueprint** and connect the repository.
3. Review the free web service and deploy. Open the service URL once the build finishes.
