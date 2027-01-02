import pandas as pd
import requests
import streamlit as st

from common import API_URL

st.title("Model performance")

try:
    response = requests.get(f"{API_URL}/model-info", timeout=60)
    response.raise_for_status()
except requests.RequestException:
    st.error("Could not load the model details. Is the API running?")
    st.stop()

metrics = response.json()["test_metrics"]

st.header("Results on 61 unseen patients")
a, b, c = st.columns(3)
a.metric("Recall", f"{metrics['recall']:.0%}")
b.metric("Precision", f"{metrics['precision']:.0%}")
c.metric("ROC-AUC", metrics["roc_auc"])

st.table(pd.DataFrame(
    metrics["confusion_matrix"],
    index=["Actually healthy", "Actually sick"],
    columns=["Predicted healthy", "Predicted sick"],
))

st.header("Model comparison")
st.table(pd.DataFrame({
    "Model": ["Baseline (always healthy)", "Logistic regression", "Random forest", "Gradient boosting"],
    "Recall": ["0.000", "0.765", "0.738", "0.756"],
    "ROC-AUC": ["0.500", "0.900", "0.886", "0.854"],
}).set_index("Model"))
st.caption("5-fold cross-validation on the training data, at the default 0.50 threshold.")

st.header("Why the threshold is 0.30")
st.write(
    "A false alarm means a healthy person has extra tests. A missed case means someone "
    "with heart disease goes untreated, which is far worse. Lowering the threshold from "
    "0.50 to 0.30 raised recall from 0.77 to 0.90 in cross-validation, at the cost of "
    "more false alarms."
)

st.header("Limitations")
st.write(
    "The model learned from only 242 patients, aged 29 to 77, at one clinic in the 1980s. "
    "68% of the patients in the dataset were men, so it may be less reliable for women. "
    "The test set has only 61 patients, so these scores could shift by several points "
    "with a different group."
)