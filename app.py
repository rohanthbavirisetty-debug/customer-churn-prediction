
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = joblib.load("churn_model.pkl")
    threshold = joblib.load("churn_threshold.pkl")
    return model, threshold

model, threshold = load_model()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3 {
    color: #172554;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 Churn Analytics")
st.sidebar.write("AI-powered customer retention")
page = st.sidebar.radio(
    "Navigation",
    ["Prediction Dashboard", "About Project"]
)

# ---------------- DASHBOARD ----------------
if page == "Prediction Dashboard":

    st.title("Customer Churn Prediction")
    st.write(
        "Analyze customer information and predict "
        "the likelihood of customer churn."
    )

    st.divider()

    # Customer information
    st.subheader("👤 Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])

    with col2:
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    with col3:
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

    st.divider()

    # Services
    st.subheader("📱 Services Information")

    col1, col2 = st.columns(2)

    with col1:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )
        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )
        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        device = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )
        tech = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )
        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )
        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    # Billing
    st.subheader("💳 Contract & Billing Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with col2:
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col3:
        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=840.0
    )

    st.divider()

    # Prediction
    if st.button("🔍 Predict Customer Churn"):

        input_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        probability = model.predict_proba(input_data)[0][1]
        prediction = probability >= threshold

        st.subheader("📈 Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Prediction Threshold",
                f"{threshold * 100:.0f}%"
            )

        with col3:
            risk = (
                "High" if probability >= 0.60
                else "Medium" if probability >= 0.35
                else "Low"
            )
            st.metric("Risk Level", risk)

        st.progress(float(probability))

        if prediction:
            st.error(
                "⚠️ This customer is predicted to churn."
            )
            st.write(
                "Recommendation: Consider customer retention "
                "offers, service support and contract options."
            )
        else:
            st.success(
                "✅ This customer is predicted to stay."
            )
            st.write(
                "Recommendation: Continue providing good "
                "customer service and monitor engagement."
            )

# ---------------- ABOUT PROJECT ----------------
else:

    st.title("About This Project")

    st.write("""
    This project uses Machine Learning to predict
    customer churn in a telecommunications company.

    **Machine Learning Models**
    - Logistic Regression
    - Random Forest

    **Technologies Used**
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit

    **Model Evaluation**
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC

    **Purpose**

    Help businesses identify customers who may leave
    their services and support customer retention.
    """)

