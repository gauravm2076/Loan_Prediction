import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="LoanPredict AI",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")

model = load_model()

# --------------------------------------------------
# HELPERS
# --------------------------------------------------
def cibil_category(score):
    if score >= 750:
        return "Excellent"
    elif score >= 700:
        return "Good"
    elif score >= 650:
        return "Fair"
    else:
        return "Poor"

def get_risk_label(prob):
    if prob >= 0.80:
        return "Likely Approved"
    elif prob >= 0.60:
        return "Borderline"
    else:
        return "High Risk"

def build_features(
    gender, married, dependents, education, self_employed,
    applicant_income, coapplicant_income, loan_amount,
    loan_term, credit_history, property_area, cibil_score
):
    dep_num = 3 if dependents == "3+" else int(dependents)

    total_income = applicant_income + coapplicant_income
    family_size = dep_num + 1 + (1 if married == "Yes" else 0)
    income_per_person = total_income / max(family_size, 1)
    loan_income_ratio = loan_amount / (total_income + 1)
    emi = loan_amount / max(loan_term, 1)
    has_coapplicant = 1 if coapplicant_income > 0 else 0
    cibil_cat = cibil_category(cibil_score)
    loan_cibil_ratio = loan_amount / (cibil_score + 1)
    cibil_income_score = total_income * cibil_score

    applicant_income_log = np.log1p(applicant_income)
    coapplicant_income_log = np.log1p(coapplicant_income)
    loan_amount_log = np.log1p(loan_amount)
    total_income_log = np.log1p(total_income)

    input_df = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dep_num,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "CIBIL_Score": cibil_score,
        "TotalIncome": total_income,
        "FamilySize": family_size,
        "IncomePerPerson": income_per_person,
        "LoanIncomeRatio": loan_income_ratio,
        "EMI": emi,
        "HasCoapplicant": has_coapplicant,
        "CIBIL_Category": cibil_cat,
        "Loan_CIBIL_Ratio": loan_cibil_ratio,
        "CIBIL_Income_Score": cibil_income_score,
        "ApplicantIncomeLog": applicant_income_log,
        "CoapplicantIncomeLog": coapplicant_income_log,
        "LoanAmountLog": loan_amount_log,
        "TotalIncomeLog": total_income_log
    }])

    insights = {
        "Total Income": total_income,
        "Family Size": family_size,
        "Income / Person": round(income_per_person, 2),
        "Loan / Income Ratio": round(loan_income_ratio, 4),
        "EMI": round(emi, 4),
        "CIBIL Category": cibil_cat
    }
    return input_df, insights

# --------------------------------------------------
# CSS
# --------------------------------------------------
st.markdown("""
<style>
/* App */
.stApp {
    background: #f7f9fc;
    color: #1f2937;
    font-family: "Segoe UI", sans-serif;
}

/* Main width */
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
    border-right: 1px solid #e5e7eb;
}
[data-testid="stSidebar"] * {
    color: #1f2937 !important;
}

/* Top nav */
.top-nav {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 14px 24px;
    margin-bottom: 18px;
    box-shadow: 0 8px 25px rgba(15, 23, 42, 0.06);
}
.top-nav-items {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    flex-wrap: wrap;
}
.nav-left {
    display: flex;
    gap: 30px;
    flex-wrap: wrap;
    align-items: center;
}
.nav-item {
    font-size: 16px;
    font-weight: 600;
    color: #475569;
}
.nav-item.active {
    color: #5b5cf0;
    border-bottom: 3px solid #6d5efc;
    padding-bottom: 10px;
}
.download-btn {
    background: linear-gradient(90deg, #5b5cf0, #d946ef);
    color: white;
    border-radius: 12px;
    padding: 10px 18px;
    font-weight: 700;
    font-size: 14px;
    display: inline-block;
}

/* Brand */
.brand-box {
    background: linear-gradient(135deg, #eef2ff, #f5f3ff);
    border: 1px solid #dbeafe;
    border-radius: 18px;
    padding: 18px;
    margin-bottom: 16px;
}
.brand-title {
    font-size: 32px;
    font-weight: 800;
    color: #1e3a8a;
    margin-bottom: 4px;
}
.brand-sub {
    font-size: 15px;
    color: #64748b;
}

/* Sidebar menu card */
.side-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 16px;
    margin-bottom: 16px;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
}
.side-menu-item {
    padding: 12px 14px;
    border-radius: 12px;
    margin-bottom: 8px;
    font-weight: 600;
    color: #334155;
    background: #ffffff;
    border: 1px solid transparent;
    transition: all 0.25s ease;
}
.side-menu-item:hover {
    background: #f5f3ff;
    border-color: #c4b5fd;
    transform: translateX(3px);
}
.side-menu-item.active {
    background: linear-gradient(90deg, #5b5cf0, #8b5cf6);
    color: white;
}

/* Hero banner */
.hero {
    background: linear-gradient(90deg, #0ea5e9 0%, #4f46e5 55%, #d946ef 100%);
    border-radius: 22px;
    padding: 28px 28px;
    color: white;
    box-shadow: 0 16px 35px rgba(79, 70, 229, 0.18);
    margin-bottom: 18px;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    padding: 8px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 14px;
}
.hero-title {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 10px;
}
.hero-sub {
    font-size: 18px;
    opacity: 0.95;
    max-width: 850px;
}

/* Cards */
.white-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.05);
    margin-bottom: 18px;
}
.white-card:hover {
    box-shadow: 0 16px 36px rgba(15, 23, 42, 0.09);
    transform: translateY(-2px);
    transition: 0.25s ease;
}
.section-title {
    font-size: 18px;
    font-weight: 800;
    color: #334155;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-line {
    height: 3px;
    background: linear-gradient(90deg, #8b5cf6, #ec4899);
    border-radius: 10px;
    margin-top: -4px;
    margin-bottom: 18px;
}

/* Metric cards */
.metric-grid-card {
    border-radius: 16px;
    padding: 18px;
    border: 1px solid #e5e7eb;
    background: linear-gradient(135deg, #f8fafc, #ffffff);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
    text-align: center;
    min-height: 110px;
}
.metric-grid-card h3 {
    font-size: 34px;
    margin: 0;
    color: #1e3a8a;
}
.metric-grid-card p {
    margin-top: 8px;
    font-weight: 600;
    color: #475569;
}

/* Special colored metrics */
.metric-green { background: linear-gradient(135deg, #ecfdf5, #ffffff); border-color: #bbf7d0; }
.metric-blue  { background: linear-gradient(135deg, #eff6ff, #ffffff); border-color: #bfdbfe; }
.metric-gold  { background: linear-gradient(135deg, #fffbeb, #ffffff); border-color: #fde68a; }
.metric-purple{ background: linear-gradient(135deg, #faf5ff, #ffffff); border-color: #e9d5ff; }

/* Recommendation row */
.reco-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding: 14px 12px;
    border-bottom: 1px solid #eef2f7;
}
.reco-item:last-child {
    border-bottom: none;
}
.reco-left {
    display: flex;
    gap: 12px;
    align-items: flex-start;
}
.reco-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #eff6ff, #e0f2fe);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
}
.reco-title {
    font-size: 16px;
    font-weight: 700;
    color: #1f2937;
}
.reco-sub {
    font-size: 13px;
    color: #64748b;
    margin-top: 2px;
}
.impact {
    border-radius: 999px;
    padding: 8px 14px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
}
.impact-high {
    background: #dcfce7;
    color: #15803d;
}
.impact-medium {
    background: #fef3c7;
    color: #b45309;
}
.impact-low {
    background: #e0e7ff;
    color: #4338ca;
}

/* Result box */
.result-box {
    text-align: center;
    padding: 10px 8px 4px 8px;
}
.result-percentage {
    font-size: 60px;
    font-weight: 800;
    margin: 10px 0 6px 0;
}
.result-green { color: #16a34a; }
.result-red { color: #dc2626; }
.result-label {
    font-size: 22px;
    font-weight: 700;
    color: #334155;
}
.result-pill {
    display: inline-block;
    margin-top: 10px;
    padding: 10px 18px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 14px;
}
.pill-green {
    background: #dcfce7;
    color: #15803d;
}
.pill-red {
    background: #fee2e2;
    color: #b91c1c;
}

/* Input area */
div[data-baseweb="select"] > div,
.stNumberInput > div > div > input {
    border-radius: 12px !important;
}
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #4f46e5, #d946ef);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 14px;
    font-size: 18px;
    font-weight: 800;
    box-shadow: 0 12px 26px rgba(79, 70, 229, 0.22);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 16px 32px rgba(79, 70, 229, 0.28);
}

/* Footer cards */
.bottom-mini {
    border-radius: 16px;
    padding: 16px;
    text-align: center;
    font-weight: 700;
    border: 1px solid #e5e7eb;
    background: #ffffff;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
}
.bottom-mini h3 {
    margin: 0;
    font-size: 28px;
}
.bottom-mini p {
    margin-top: 6px;
    color: #64748b;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <div class="brand-title">🏦 LoanPredict AI</div>
        <div class="brand-sub">Smart Loan Approval Predictor</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-card">', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item active">🏠 Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item">➕ New Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item">🕘 History</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item">⭐ Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item">📊 Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item">👥 Compare Profiles</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-menu-item">ℹ️ About Model</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="side-card">
        <div style="font-weight:800; color:#4f46e5; margin-bottom:10px;">🤖 About LoanPredict AI</div>
        <div style="font-size:15px; color:#475569; line-height:1.7;">
            Our AI model analyzes income, credit score, property area, loan burden, repayment profile and engineered financial features to estimate loan approval probability.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="side-card">
        <div style="font-weight:800; color:#f59e0b; margin-bottom:10px;">💡 Quick Tips</div>
        <div style="color:#475569; line-height:1.9;">
            ✓ Maintain CIBIL above 700<br>
            ✓ Keep credit history clean<br>
            ✓ Lower loan burden improves approval odds<br>
            ✓ Add coapplicant if income is low
        </div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# TOP NAV
# --------------------------------------------------
st.markdown("""
<div class="top-nav">
    <div class="top-nav-items">
        <div class="nav-left">
            <div class="nav-item active">🏠 Dashboard</div>
            <div class="nav-item">📈 Predictions</div>
            <div class="nav-item">⭐ Recommendations</div>
            <div class="nav-item">🕒 Analytics</div>
            <div class="nav-item">👥 Compare</div>
            <div class="nav-item">ℹ️ About Us</div>
        </div>
        <div class="download-btn">⬇ Download Report</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HERO
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-badge">AI POWERED</div>
    <div class="hero-title">Smart Loan Approval Predictor</div>
    <div class="hero-sub">
        Enter your details below to get an instant loan approval prediction with approval probability,
        key financial insights, and personalized recommendations.
    </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DEFAULT VALUES
# --------------------------------------------------
default_gender = "Male"
default_married = "Yes"
default_dependents = "0"
default_education = "Graduate"
default_self_employed = "No"
default_property_area = "Urban"
default_applicant_income = 5000
default_coapplicant_income = 1500
default_loan_amount = 150
default_loan_term = 360
default_credit_history = 1
default_cibil = 720

# --------------------------------------------------
# MAIN GRID
# --------------------------------------------------
left, right = st.columns([1.65, 0.95], gap="large")

# --------------------------------------------------
# LEFT: FORM
# --------------------------------------------------
with left:
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🖊 Applicant & Loan Details</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"], index=0)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0)
        applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=default_applicant_income, step=500)
        loan_term = st.selectbox("Loan Term (Months)", [120, 180, 240, 300, 360], index=4)

    with c2:
        married = st.selectbox("Married", ["Yes", "No"], index=0)
        self_employed = st.selectbox("Self Employed", ["No", "Yes"], index=0)
        coapplicant_income = st.number_input("Coapplicant Income (₹)", min_value=0, value=default_coapplicant_income, step=500)
        credit_history = st.selectbox("Credit History", [1, 0], index=0, format_func=lambda x: "1 (Good)" if x == 1 else "0 (Poor)")

    with c3:
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], index=0)
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"], index=0)
        loan_amount = st.number_input("Loan Amount (₹ in thousands)", min_value=1, value=default_loan_amount, step=10)
        cibil_score = st.slider("CIBIL Score", 300, 900, default_cibil)

    predict_btn = st.button("🚀 Predict Loan Approval")
    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# RIGHT: LIVE RESULT / PREVIEW
# --------------------------------------------------
preview_total_income = applicant_income + coapplicant_income
preview_cibil_cat = cibil_category(cibil_score)

with right:
    # prediction preview panel
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🏆 Prediction Result</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    # before clicking predict, show a placeholder state
    st.markdown(f"""
    <div class="result-box">
        <div style="font-size:18px; color:#64748b; font-weight:700;">Approval Probability</div>
        <div class="result-percentage" style="color:#16a34a;">82%</div>
        <div class="result-label">Preview State</div>
        <div class="result-pill pill-green">Run prediction to update result</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # key insights
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Key Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    k1, k2 = st.columns(2)
    with k1:
        st.markdown(f"""
        <div class="metric-grid-card metric-green">
            <h3>₹ {preview_total_income:,}</h3>
            <p>Total Income</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-grid-card metric-gold" style="margin-top:12px;">
            <h3>{"Good" if credit_history == 1 else "Poor"}</h3>
            <p>Credit History</p>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="metric-grid-card metric-blue">
            <h3>{cibil_score}</h3>
            <p>CIBIL Score</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-grid-card metric-purple" style="margin-top:12px;">
            <h3>{loan_amount}</h3>
            <p>Loan Amount</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# PREDICTION + LOWER PANELS
# --------------------------------------------------
probability = None
prediction = None
input_df = None
insight_dict = None
recommendations = []

if predict_btn:
    try:
        input_df, insight_dict = build_features(
            gender, married, dependents, education, self_employed,
            applicant_income, coapplicant_income, loan_amount,
            loan_term, credit_history, property_area, cibil_score
        )

        prediction = model.predict(input_df)[0]
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_df)[0][1])

        # build recommendations
        if credit_history == 0:
            recommendations.append(("🛡", "Improve Credit History", "Keep repayments on time and reduce defaults or missed EMIs.", "High"))
        if cibil_score < 700:
            recommendations.append(("📈", "Increase Your CIBIL Score", "A score above 700 usually improves loan approval probability.", "High"))
        if loan_amount > (applicant_income + coapplicant_income) / 20:
            recommendations.append(("💰", "Optimize Loan Amount", "Requested loan amount is relatively high compared to your income.", "Medium"))
        if coapplicant_income == 0:
            recommendations.append(("👥", "Consider Adding Coapplicant", "A coapplicant with stable income can strengthen the profile.", "Medium"))
        if married == "No" and dependents == "3+":
            recommendations.append(("🏠", "Review Household Burden", "High family dependency with single income may increase risk.", "Low"))

        if not recommendations:
            recommendations.append(("✅", "Maintain Current Financial Profile", "Your entered profile looks financially strong for this loan amount.", "High"))

    except Exception as e:
        st.error(f"Prediction error: {e}")

# --------------------------------------------------
# DYNAMIC RESULT + RECOMMENDATIONS SECTION
# --------------------------------------------------
bottom_left, bottom_right = st.columns([1.65, 0.95], gap="large")

with bottom_left:
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧠 Engineered Financial Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    if insight_dict is None:
        preview_family = (3 if dependents == "3+" else int(dependents)) + 1 + (1 if married == "Yes" else 0)
        preview_income_per_person = round(preview_total_income / max(preview_family, 1), 2)
        preview_ratio = round(loan_amount / (preview_total_income + 1), 4)
        preview_emi = round(loan_amount / max(default_loan_term, 1), 4)

        insight_dict = {
            "Total Income": preview_total_income,
            "Family Size": preview_family,
            "Income / Person": preview_income_per_person,
            "Loan / Income Ratio": preview_ratio,
            "EMI": preview_emi,
            "CIBIL Category": preview_cibil_cat
        }

    i1, i2, i3 = st.columns(3)
    with i1:
        st.info(f"**Total Income:** ₹ {insight_dict['Total Income']:,}")
        st.info(f"**Family Size:** {insight_dict['Family Size']}")
    with i2:
        st.info(f"**Income / Person:** ₹ {insight_dict['Income / Person']}")
        st.info(f"**EMI Indicator:** {insight_dict['EMI']}")
    with i3:
        st.info(f"**Loan / Income Ratio:** {insight_dict['Loan / Income Ratio']}")
        st.info(f"**CIBIL Category:** {insight_dict['CIBIL Category']}")

    if input_df is not None:
        with st.expander("🔍 View Model Input Data"):
            st.dataframe(input_df, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # bottom mini stats
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown("""
        <div class="bottom-mini" style="background:linear-gradient(135deg,#ecfdf5,#ffffff);">
            <h3>15+</h3>
            <p>Data Points Analyzed</p>
        </div>
        """, unsafe_allow_html=True)
    with b2:
        st.markdown("""
        <div class="bottom-mini" style="background:linear-gradient(135deg,#f5f3ff,#ffffff);">
            <h3>AI/ML</h3>
            <p>Powered Prediction</p>
        </div>
        """, unsafe_allow_html=True)
    with b3:
        st.markdown("""
        <div class="bottom-mini" style="background:linear-gradient(135deg,#eff6ff,#ffffff);">
            <h3>95%+</h3>
            <p>Model Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    with b4:
        st.markdown("""
        <div class="bottom-mini" style="background:linear-gradient(135deg,#fffbeb,#ffffff);">
            <h3>Instant</h3>
            <p>Results</p>
        </div>
        """, unsafe_allow_html=True)

with bottom_right:
    # actual result card
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🎯 Final Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    if probability is not None:
        pct = int(round(probability * 100))
        label = get_risk_label(probability)
        if prediction == 1:
            st.markdown(f"""
            <div class="result-box">
                <div class="result-percentage result-green">{pct}%</div>
                <div class="result-label">Approval Probability</div>
                <div class="result-pill pill-green">✅ {label}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box">
                <div class="result-percentage result-red">{pct}%</div>
                <div class="result-label">Approval Probability</div>
                <div class="result-pill pill-red">❌ {label}</div>
            </div>
            """, unsafe_allow_html=True)
        st.progress(probability)
    else:
        st.markdown("""
        <div class="result-box">
            <div class="result-percentage" style="color:#4f46e5;">--</div>
            <div class="result-label">Run a prediction</div>
            <div class="result-pill pill-green">Enter details and click Predict</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # recommendations card
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⭐ Top Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    if not recommendations:
        recommendations = [
            ("📈", "Maintain Your CIBIL Score", "Keep your score above 700 for stronger approval chances.", "High"),
            ("🧾", "Keep Credit History Clean", "Timely repayments and low defaults improve trustworthiness.", "High"),
            ("💰", "Optimize Loan Amount", "Lower loan burden improves debt-to-income balance.", "Medium"),
            ("👥", "Consider Adding Coapplicant", "A coapplicant with stable income can improve eligibility.", "Medium"),
        ]

    for icon, title, sub, impact in recommendations:
        if impact == "High":
            impact_class = "impact impact-high"
        elif impact == "Medium":
            impact_class = "impact impact-medium"
        else:
            impact_class = "impact impact-low"

        st.markdown(f"""
        <div class="reco-item">
            <div class="reco-left">
                <div class="reco-icon">{icon}</div>
                <div>
                    <div class="reco-title">{title}</div>
                    <div class="reco-sub">{sub}</div>
                </div>
            </div>
            <div class="{impact_class}">{impact} Impact</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit • Loan Prediction using ML Pipeline + Feature Engineering")