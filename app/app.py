# notebooks/app.py
import json
import joblib
import pandas as pd
import streamlit as st

# ---------- Page setup & light styling ----------
st.set_page_config(page_title="Weight-Loss PITE Tool", page_icon="⚖️", layout="centered")
st.markdown("""
<style>
.block-container { max-width: 820px; padding-top: 1rem; }
[data-testid="stMetricValue"] { font-size: 1.6rem; }
h2, h3 { margin-top: 0.8rem; }
</style>
""", unsafe_allow_html=True)

st.title("🔧 Personalized Weight-Loss Prediction (PITE)")
st.write("Enter baseline characteristics to estimate the **personalized effect** of Caloric Restriction vs Control.")

# ---------- Load models + feature list  ----------
@st.cache_resource
def load_artifacts():
    control_model   = joblib.load("../models/control_model.pkl")
    treatment_model = joblib.load("../models/model_treatment.pkl")
    with open("../models/feature_columns.json", "r") as f:
        feature_cols = json.load(f)
    return control_model, treatment_model, feature_cols

CONTROL_MODEL, TREATMENT_MODEL, FEATURE_COLUMNS = load_artifacts()

CATEGORICAL_VARS = ["gender", "ethnic", "race", "marstat", "educate", "faminc"]
NUMERIC_VARS     = ["age", "height", "wt_bl"]
ALL_INPUTS       = CATEGORICAL_VARS + NUMERIC_VARS

def encode_row(patient_dict: dict) -> pd.DataFrame:
    """Convert a single patient dict to a 1-row feature matrix aligned with training features."""
    df = pd.DataFrame([patient_dict], columns=ALL_INPUTS)
    for col in NUMERIC_VARS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    X = pd.get_dummies(df, columns=CATEGORICAL_VARS, drop_first=True)
    X = X.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return X

# ---------- input form ----------
st.subheader("Patient Baseline Inputs")
with st.form("patient_form"):
    age    = st.number_input("Age (years)", min_value=18, max_value=80, value=45)
    gender = st.selectbox("Gender", ["Female", "Male"])
    ethnic = st.selectbox("Ethnicity", ["Not Hispanic or Latino", "Hispanic or Latino"])
    race   = st.selectbox("Race", ["White", "Black or African American", "Asian", "Other/Unknown"])
    mar    = st.selectbox("Marital Status", ["Married", "Single", "Divorced/Separated", "Widowed"])
    edu    = st.selectbox("Education", [
        "Some college/Associates degree",
        "College",
        "Non-doctoral graduate degree",
        "Doctoral degree"
    ])
    inc    = st.selectbox("Family Income", [
        "$40,000 - $59,999",
        "$60,000 - $79,999",
        "$80,000 - $99,999",
        "Greater than $100,000"
    ])
    height = st.number_input("Height (cm)", min_value=120.0, max_value=210.0, value=165.0)
    wt_bl  = st.number_input("Baseline Weight (kg)", min_value=40.0, max_value=220.0, value=82.0)

    submitted = st.form_submit_button("Compute Personalized Effect")

# ---------- Store the last submitted patient so What-if doesn't reset ----------
if submitted:
    st.session_state["base_patient"] = {
        "age": float(age),
        "gender": gender,
        "ethnic": ethnic,
        "race": race,
        "marstat": mar,
        "educate": edu,
        "faminc": inc,
        "height": float(height),
        "wt_bl": float(wt_bl)
    }

# ---------- Show results if we have a stored patient ----------
if "base_patient" in st.session_state:
    patient = st.session_state["base_patient"]

    # BMI + simple validation
    bmi = patient["wt_bl"] / ((patient["height"] / 100) ** 2)
    st.caption(f"Estimated BMI at baseline: **{bmi:.1f} kg/m²**")
    if patient["wt_bl"] < 45 or patient["height"] < 130:
        st.warning("These inputs are unusual; please double-check height/weight.")

    # Encode & predict (base)
    X_base = encode_row(patient)
    mu1 = float(TREATMENT_MODEL.predict(X_base)[0])  # % change if CR
    mu0 = float(CONTROL_MODEL.predict(X_base)[0])    # % change if Control
    ite = mu1 - mu0
    rec = "Caloric Restriction" if ite < 0 else "Control"

    st.subheader("Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted % change (CR)", f"{mu1:.2f}%")
    c2.metric("Predicted % change (Control)", f"{mu0:.2f}%")
    c3.metric("Personalized Effect (ITE)", f"{ite:.2f} pp")

    if rec == "Caloric Restriction":
        st.success(f"Recommended: {rec}")
    else:
        st.info(f"Recommended: {rec}")

    st.caption("ITE = predicted (CR) − predicted (Control). Negative ITE means more expected weight loss with CR.")

    # ---------- What-if analysis (stable sliders using session_state keys) ----------
    with st.expander("What-if analysis"):
        delta_w = st.slider(
            "Adjust weight (kg)",
            -10.0, 10.0,
            value=st.session_state.get("delta_w", 0.0),
            step=0.5,
            key="delta_w"
        )
        delta_a = st.slider(
            "Adjust age (years)",
            -10, 10,
            value=st.session_state.get("delta_a", 0),
            step=1,
            key="delta_a"
        )

        patient_whatif = dict(patient)
        patient_whatif["wt_bl"] = patient["wt_bl"] + float(delta_w)
        patient_whatif["age"]   = patient["age"] + int(delta_a)

        X_w = encode_row(patient_whatif)
        mu1_w = float(TREATMENT_MODEL.predict(X_w)[0])
        mu0_w = float(CONTROL_MODEL.predict(X_w)[0])
        ite_w = mu1_w - mu0_w

        st.write(
            f"New ITE with tweaks: **{ite_w:.2f} pp** "
            f"(CR {mu1_w:.2f}%, Control {mu0_w:.2f}%)"
        )
else:
    st.info("Fill the form and click **Compute Personalized Effect** to see results and the what-if analysis.")

# ---------- About ----------
with st.expander("About this tool"):
    st.markdown("""
**Method**: T-learner with Random Forests trained on the CALERIE Phase 2 public dataset.  
**Outcome**: % weight change at 12 months.  
**Interpretation**: ITE = predicted CR − predicted Control. Negative ITE → more expected weight loss with CR.  
**Limitations**: Research tool only; predictions depend on baseline inputs and may not generalize beyond CALERIE eligibility.
""")
