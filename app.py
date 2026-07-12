import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import sqlite3

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="LoanPredict AI",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL (with safe error handling)
# --------------------------------------------------
@st.cache_resource
def load_model():
    try:
        return joblib.load("loan_model.pkl")
    except FileNotFoundError:
        return None
    except Exception:
        return None

model = load_model()
# --------------------------------------------------
# DATABASE
# --------------------------------------------------
conn = sqlite3.connect("loan.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS loan_history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT,
    gender TEXT,
    married TEXT,
    dependents TEXT,
    education TEXT,
    self_employed TEXT,
    applicant_income REAL,
    coapplicant_income REAL,
    loan_amount REAL,
    loan_term INTEGER,
    credit_history INTEGER,
    property_area TEXT,
    cibil_score INTEGER,
    probability REAL,
    prediction TEXT
)
""")

conn.commit()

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

def build_recommendations(credit_history, cibil_score, loan_amount, total_income, coapplicant_income, married, dependents):
    recommendations = []
    if credit_history == 0:
        recommendations.append(("🛡", "Improve Credit History", "Keep repayments on time and reduce defaults or missed EMIs.", "High"))
    if cibil_score < 700:
        recommendations.append(("📈", "Increase Your CIBIL Score", "A score above 700 usually improves loan approval probability.", "High"))
    if loan_amount > total_income / 20:
        recommendations.append(("💰", "Optimize Loan Amount", "Requested loan amount is relatively high compared to your income.", "Medium"))
    if coapplicant_income == 0:
        recommendations.append(("👥", "Consider Adding Coapplicant", "A coapplicant with stable income can strengthen the profile.", "Medium"))
    if married == "No" and dependents == "3+":
        recommendations.append(("🏠", "Review Household Burden", "High family dependency with single income may increase risk.", "Low"))
    if not recommendations:
        recommendations.append(("✅", "Maintain Current Financial Profile", "Your entered profile looks financially strong for this loan amount.", "High"))
    return recommendations

def save_prediction(
    gender,
    married,
    dependents,
    education,
    self_employed,
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_term,
    credit_history,
    property_area,
    cibil_score,
    probability,
    prediction
):

    cursor.execute("""
    INSERT INTO loan_history(
        time,
        gender,
        married,
        dependents,
        education,
        self_employed,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_term,
        credit_history,
        property_area,
        cibil_score,
        probability,
        prediction
    )
    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """,(
        str(pd.Timestamp.now()),
        gender,
        married,
        dependents,
        education,
        self_employed,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_term,
        credit_history,
        property_area,
        cibil_score,
        probability,
        prediction
    ))

    conn.commit()

def make_gauge(pct, is_approved):
    color = "#16a34a" if is_approved else "#dc2626"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 42, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 60], "color": "#fee2e2"},
                {"range": [60, 80], "color": "#fef3c7"},
                {"range": [80, 100], "color": "#dcfce7"},
            ],
        }
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI"}
    )
    return fig

# --------------------------------------------------
# CSS
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: #f7f9fc;
    color: #1f2937;
    font-family: "Segoe UI", sans-serif;
}
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
    border-right: 1px solid #e5e7eb;
}
[data-testid="stSidebar"] * {
    color: #1f2937 !important;
}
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
.side-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 16px;
    margin-bottom: 16px;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
}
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
.metric-green { background: linear-gradient(135deg, #ecfdf5, #ffffff); border-color: #bbf7d0; }
.metric-blue  { background: linear-gradient(135deg, #eff6ff, #ffffff); border-color: #bfdbfe; }
.metric-gold  { background: linear-gradient(135deg, #fffbeb, #ffffff); border-color: #fde68a; }
.metric-purple{ background: linear-gradient(135deg, #faf5ff, #ffffff); border-color: #e9d5ff; }
.reco-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding: 14px 12px;
    border-bottom: 1px solid #eef2f7;
}
.reco-item:last-child { border-bottom: none; }
.reco-left { display: flex; gap: 12px; align-items: flex-start; }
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
.reco-title { font-size: 16px; font-weight: 700; color: #1f2937; }
.reco-sub { font-size: 13px; color: #64748b; margin-top: 2px; }
.impact { border-radius: 999px; padding: 8px 14px; font-size: 12px; font-weight: 700; white-space: nowrap; }
.impact-high { background: #dcfce7; color: #15803d; }
.impact-medium { background: #fef3c7; color: #b45309; }
.impact-low { background: #e0e7ff; color: #4338ca; }
.result-box { text-align: center; padding: 10px 8px 4px 8px; }
.result-label { font-size: 22px; font-weight: 700; color: #334155; }
.result-pill {
    display: inline-block;
    margin-top: 10px;
    padding: 10px 18px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 14px;
}
.pill-green { background: #dcfce7; color: #15803d; }
.pill-red { background: #fee2e2; color: #b91c1c; }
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
.bottom-mini {
    border-radius: 16px;
    padding: 16px;
    text-align: center;
    font-weight: 700;
    border: 1px solid #e5e7eb;
    background: #ffffff;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
}
.bottom-mini h3 { margin: 0; font-size: 28px; }
.bottom-mini p { margin-top: 6px; color: #64748b; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SESSION STATE (prediction history)
# --------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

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

    st.markdown("""
    <div class="side-card">
        <div style="font-weight:800; color:#4f46e5; margin-bottom:10px;">🤖 About LoanPredict AI</div>
        <div style="font-size:15px; color:#475569; line-height:1.7;">
            Our AI model analyzes income, credit score, property area, loan burden, repayment profile and engineered
            financial features to estimate loan approval probability.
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

    if model is None:
        st.warning("⚠️ loan_model.pkl not found. Place it next to app.py to enable predictions.")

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
# REAL NAVIGATION (functional tabs, not decorative divs)
# --------------------------------------------------
tab_dashboard, tab_history, tab_database, tab_analytics, tab_about = st.tabs(
    ["🏠 Dashboard", "🕘 History", "💾 Database", "📊 Analytics", "ℹ️ About Model"]
)

# ==================================================
# TAB 1: DASHBOARD (form + prediction)
# ==================================================
with tab_dashboard:
    left, right = st.columns([1.65, 0.95], gap="large")

    with left:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🖊 Applicant & Loan Details</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

        # Wrapped in a form so the app only reruns on submit, not on every widget change
        with st.form("loan_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"], index=0)
                education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0)
                applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=5000, step=500)
                loan_term = st.selectbox("Loan Term (Months)", [120, 180, 240, 300, 360], index=4)

            with c2:
                married = st.selectbox("Married", ["Yes", "No"], index=0)
                self_employed = st.selectbox("Self Employed", ["No", "Yes"], index=0)
                coapplicant_income = st.number_input("Coapplicant Income (₹)", min_value=0, value=1500, step=500)
                credit_history = st.selectbox(
                    "Credit History", [1, 0], index=0,
                    format_func=lambda x: "1 (Good)" if x == 1 else "0 (Poor)"
                )

            with c3:
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], index=0)
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"], index=0)
                loan_amount = st.number_input("Loan Amount (₹ in thousands)", min_value=1, value=150, step=10)
                cibil_score = st.slider("CIBIL Score", 300, 900, 720)

            predict_btn = st.form_submit_button("🚀 Predict Loan Approval")

        st.markdown('</div>', unsafe_allow_html=True)

    # Live insight preview - recomputed from current form values, no more hardcoded numbers
    total_income = applicant_income + coapplicant_income
    cibil_cat = cibil_category(cibil_score)

    with right:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📊 Key Insights</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

        k1, k2 = st.columns(2)
        with k1:
            st.markdown(f"""
            <div class="metric-grid-card metric-green">
                <h3>₹ {total_income:,}</h3>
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
                <p>CIBIL Score ({cibil_cat})</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="metric-grid-card metric-purple" style="margin-top:12px;">
                <h3>{loan_amount}</h3>
                <p>Loan Amount (₹k)</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------
    # Run prediction on submit
    # ------------------------------------------------
    probability = None
    prediction = None
    input_df = None
    insight_dict = None
    recommendations = []

    if predict_btn:
        if model is None:
            st.error("No model loaded — add loan_model.pkl next to app.py before predicting.")
        else:
            try:
                input_df, insight_dict = build_features(
                    gender, married, dependents, education, self_employed,
                    applicant_income, coapplicant_income, loan_amount,
                    loan_term, credit_history, property_area, cibil_score
                )

                prediction = model.predict(input_df)[0]
                if hasattr(model, "predict_proba"):
                    probability = float(model.predict_proba(input_df)[0][1])
                else:
                    probability = float(prediction)

                save_prediction(
    gender,
    married,
    dependents,
    education,
    self_employed,
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_term,
    credit_history,
    property_area,
    cibil_score,
    probability,
    "Approved" if prediction == 1 else "Rejected"
)

                recommendations = build_recommendations(
                    credit_history, cibil_score, loan_amount, total_income,
                    coapplicant_income, married, dependents
                )

                # Save to session history so the History tab has real data
                st.session_state.history.append({
                    "Time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Total Income": total_income,
                    "Loan Amount": loan_amount,
                    "CIBIL Score": cibil_score,
                    "Credit History": "Good" if credit_history == 1 else "Poor",
                    "Probability": round(probability, 4) if probability is not None else None,
                    "Result": "Approved" if prediction == 1 else "Rejected"
                })

            except Exception as e:
                st.error(f"Prediction error: {e}")

    # ------------------------------------------------
    # Result + Insights + Recommendations
    # ------------------------------------------------
    bottom_left, bottom_right = st.columns([1.65, 0.95], gap="large")

    with bottom_left:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🧠 Engineered Financial Insights</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

        if insight_dict is None:
            # Live-recomputed preview (bug fix: uses the selected loan_term, not a stale default)
            preview_family = (3 if dependents == "3+" else int(dependents)) + 1 + (1 if married == "Yes" else 0)
            insight_dict = {
                "Total Income": total_income,
                "Family Size": preview_family,
                "Income / Person": round(total_income / max(preview_family, 1), 2),
                "Loan / Income Ratio": round(loan_amount / (total_income + 1), 4),
                "EMI": round(loan_amount / max(loan_term, 1), 4),
                "CIBIL Category": cibil_cat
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

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.markdown("""
            <div class="bottom-mini" style="background:linear-gradient(135deg,#ecfdf5,#ffffff);">
                <h3>15+</h3><p>Data Points Analyzed</p>
            </div>""", unsafe_allow_html=True)
        with b2:
            st.markdown("""
            <div class="bottom-mini" style="background:linear-gradient(135deg,#f5f3ff,#ffffff);">
                <h3>AI/ML</h3><p>Powered Prediction</p>
            </div>""", unsafe_allow_html=True)
        with b3:
            st.markdown(f"""
            <div class="bottom-mini" style="background:linear-gradient(135deg,#eff6ff,#ffffff);">
                <h3>{len(st.session_state.history)}</h3><p>Predictions This Session</p>
            </div>""", unsafe_allow_html=True)
        with b4:
            st.markdown("""
            <div class="bottom-mini" style="background:linear-gradient(135deg,#fffbeb,#ffffff);">
                <h3>Instant</h3><p>Results</p>
            </div>""", unsafe_allow_html=True)

    with bottom_right:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 Final Prediction</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

        if probability is not None:
            pct = int(round(probability * 100))
            label = get_risk_label(probability)
            is_approved = prediction == 1

            st.plotly_chart(make_gauge(pct, is_approved), use_container_width=True, config={"displayModeBar": False})

            pill_class = "pill-green" if is_approved else "pill-red"
            icon = "✅" if is_approved else "❌"
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">Approval Probability</div>
                <div class="result-pill {pill_class}">{icon} {label}</div>
            </div>
            """, unsafe_allow_html=True)

            # Real download button (CSV of this prediction) instead of a fake styled div
            report_df = pd.DataFrame([{
                **insight_dict,
                "Approval Probability": probability,
                "Prediction": "Approved" if is_approved else "Rejected"
            }])
            st.download_button(
                "⬇ Download Report (CSV)",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name="loan_prediction_report.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.markdown("""
            <div class="result-box">
                <div class="result-percentage" style="color:#4f46e5; font-size:44px; font-weight:800;">--</div>
                <div class="result-label">Run a prediction</div>
                <div class="result-pill pill-green">Enter details and click Predict</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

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
            impact_class = {"High": "impact impact-high", "Medium": "impact impact-medium"}.get(impact, "impact impact-low")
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

# ==================================================
# TAB 2: HISTORY (real session data, not a decorative label)
# ==================================================
with tab_history:
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🕘 Prediction History (this session)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No predictions yet. Run a prediction from the Dashboard tab to see it appear here.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)

        colA, colB = st.columns(2)
        with colA:
            st.download_button(
                "⬇ Download Full History (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="loan_prediction_history.csv",
                mime="text/csv"
            )
        with colB:
            if st.button("🗑 Clear History"):
                st.session_state.history = []
                st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ==================================================
# TAB 3: DATABASE
# ==================================================
with tab_database:
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💾 Saved Loan Applications</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)
    df = pd.read_sql_query("SELECT * FROM loan_history ORDER BY id DESC", conn)
    if df.empty:
        st.info("No records found.")
    else:
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇ Download Database",df.to_csv(index=False).encode(),"loan_database.csv","text/csv")
    if st.button("🗑 Delete All Records"):
        cursor.execute("DELETE FROM loan_history")
        conn.commit()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# ==================================================
# TAB 3: ANALYTICS (derived from real session history)
# ==================================================
with tab_analytics:
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Session Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("Run a few predictions to see analytics here.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Predictions", len(hist_df))
        with m2:
            approved_pct = (hist_df["Result"] == "Approved").mean() * 100
            st.metric("Approval Rate", f"{approved_pct:.0f}%")
        with m3:
            avg_prob = hist_df["Probability"].mean()
            st.metric("Avg. Approval Probability", f"{avg_prob:.2f}" if pd.notnull(avg_prob) else "--")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_df["Time"], y=hist_df["Probability"],
            mode="lines+markers", line=dict(color="#5b5cf0", width=3),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title="Approval Probability Over Session",
            height=320, margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(range=[0, 1])
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ==================================================
# TAB 4: ABOUT MODEL
# ==================================================
with tab_about:
    st.markdown('<div class="white-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">ℹ️ About the Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    st.write(
        "LoanPredict AI analyzes applicant income, credit score, property area, loan burden, "
        "repayment history, and engineered financial features to estimate loan approval probability."
    )

    if model is None:
        st.warning("Model not loaded, so live feature importance can't be shown.")
    elif hasattr(model, "feature_importances_"):
        try:
            importances = model.feature_importances_
            feature_names = getattr(model, "feature_names_in_", [f"Feature {i}" for i in range(len(importances))])
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(
                "Importance", ascending=True
            ).tail(15)
            fig = go.Figure(go.Bar(
                x=imp_df["Importance"], y=imp_df["Feature"], orientation="h",
                marker=dict(color="#8b5cf6")
            ))
            fig.update_layout(
                title="Top Feature Importances", height=450,
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Could not render feature importances: {e}")
    else:
        st.info("This model type doesn't expose feature_importances_.")

    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit • Loan Prediction using ML Pipeline + Feature Engineering")
