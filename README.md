# Iris species predictor

Choose a sample or edit measurements for a live prediction. Turn off live prediction to use the **Predict** button. The app trains logistic regression on scikit-learn’s built-in Iris dataset. No CSV or saved model is needed.

## Run locally with Python 3.13

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy to Render

1. Push this folder to a GitHub repository with render.yaml at the repository root.
2. In the Render dashboard, choose **New → Blueprint** and connect the repository.
3. Review the free web service and deploy. Open the service URL once the build finishes.
