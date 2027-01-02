import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Heart Disease Risk Predictor")
st.info(
    "This is an educational project, not a medical tool, and it can be wrong. "
    "If you're worried about your heart, please talk to a doctor. "
    "If you have chest pain right now, get emergency help."
)

SEX = {"Female": 0, "Male": 1}
YES_NO = {"No": 0, "Yes": 1}
CHEST_PAIN = {"Typical angina": 1, "Atypical angina": 2, "Non-anginal pain": 3, "No chest pain (asymptomatic)": 4}
ECG = {"Normal": 0, "ST-T wave abnormality": 1, "Left ventricular hypertrophy": 2}
SLOPE = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
THAL = {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7}
FEATURE_NAMES = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Maximum heart rate", "exang": "Chest pain during exercise",
    "oldpeak": "ST depression", "slope": "Slope of ST segment",
    "ca": "Number of major vessels", "thal": "Thallium scan result",
}

def describe(push):
    size = abs(push)
    if size >= 1:
        return "strongly"
    if size >= 0.4:
        return "moderately"
    return "slightly"


with st.form("patient_form"):
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age", 18, 100, 55)
        sex = st.selectbox("Sex", list(SEX))
        cp = st.selectbox("Chest pain type", list(CHEST_PAIN))
        trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
        chol = st.number_input("Cholesterol (mg/dL)", 100, 600, 240)
        fbs = st.selectbox("Fasting blood sugar above 120 mg/dL?", list(YES_NO))
        restecg = st.selectbox("Resting ECG", list(ECG))

    with right:
        thalach = st.number_input("Maximum heart rate reached", 70, 203, 150)
        exang = st.selectbox("Chest pain during exercise?", list(YES_NO))
        oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope = st.selectbox("Slope of ST segment", list(SLOPE))
        ca = st.selectbox("Major vessels coloured (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thallium scan result", list(THAL))

    submitted = st.form_submit_button("Predict")


if submitted:
    patient = {
        "age": age, "sex": SEX[sex], "cp": CHEST_PAIN[cp], "trestbps": trestbps,
        "chol": chol, "fbs": YES_NO[fbs], "restecg": ECG[restecg], "thalach": thalach,
        "exang": YES_NO[exang], "oldpeak": oldpeak, "slope": SLOPE[slope],
        "ca": ca, "thal": THAL[thal],
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=patient, timeout=60)
        response.raise_for_status()
    except requests.RequestException:
        st.error("Could not get a prediction. Is the API running?")
        st.stop()

    result = response.json()
    st.metric("Predicted risk", f"{result['probability']:.1%}")
    if result["high_risk"]:
        st.warning("Flagged as higher risk")
    else:
        st.success("Flagged as lower risk")

    st.subheader("What influenced this result most")
    for reason in result["reasons"]:
        name = FEATURE_NAMES[reason["feature"]]
        arrow = "🔺" if reason["effect"] == "raises" else "🔻"
        st.write(f"{arrow} **{name}** {describe(reason['push'])} {reason['effect']} the predicted risk")
    st.caption("Compared with the average patient in the training data.")