"""
BUS 458 Final Project: Lender Match Advisor
Scores an applicant at Lenders A, B and C and recommends the lender with the highest expected payout.
"""

import streamlit as st
import pickle
import pandas as pd


# ---------------------------------------------------------
# 1. PAGE SETUP & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Lender Match Advisor", layout="centered")

with open("my_model.pkl", "rb") as file:
    model = pickle.load(file)

CUTOFF = 0.1315
PAYOUTS = {"A": 250, "B": 350, "C": 150}
SECTORS = ["information_technology", "health_care", "financials", "real_estate", "consumer_staples",
           "industrials", "materials", "communication_services", "energy", "utilities",
           "consumer_discretionary", "Unknown"]


def pretty(text):
    return "None / Unknown" if text == "Unknown" else text.replace("_", " ").title()


st.title("Lender Match Advisor")
st.write("BUS 458 Final Project: Loan Approval and Lender Recommendation")
st.markdown(
    "Enter an applicant's information in the sidebar to see their **approval chance at each lender** "
    "and which lender gives the **highest expected payout**."
)

# ---------------------------------------------------------
# 2. APPLICANT INPUTS (SIDEBAR)
# ---------------------------------------------------------
st.sidebar.header("Applicant Information")

with st.sidebar.form("applicant_form"):
    fico = st.slider("FICO Score", min_value=300, max_value=850, value=650, step=1)
    income = st.number_input("Monthly Gross Income ($)", min_value=0, max_value=15000, value=5000, step=100)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=300, max_value=3500, value=1600, step=50)
    loan = st.number_input("Requested Loan Amount ($)", min_value=5000, max_value=125000, value=40000, step=1000)
    status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"], format_func=pretty)
    sector = st.selectbox("Employment Sector", SECTORS, format_func=pretty)
    submitted = st.form_submit_button("Find the Best Lender", type="primary")


# ---------------------------------------------------------
# 3. PREPROCESSING & SCORING (same encoding as training)
# ---------------------------------------------------------
def score_lender(lender):
    applicant = pd.DataFrame({
        "Requested_Loan_Amount": [loan],
        "FICO_score": [fico],
        "Monthly_Gross_Income": [income],
        "Monthly_Housing_Payment": [housing],
        "Employment_Status": [status],
        "Employment_Sector": [sector],
        "Lender": [lender],
    })
    applicant = pd.get_dummies(applicant, columns=["Employment_Status", "Employment_Sector", "Lender"], dtype=int)

    # Add any columns the model expects but this applicant doesn't have, then match the training order
    for col in model.feature_names_in_:
        if col not in applicant.columns:
            applicant[col] = 0
    applicant = applicant[model.feature_names_in_]

    return model.predict_proba(applicant)[0, 1]


# ---------------------------------------------------------
# 4. RESULTS
# ---------------------------------------------------------
if not submitted:
    st.info("Fill in the applicant's information and click **Find the Best Lender**.")
else:
    rows = []
    for lender, payout in PAYOUTS.items():
        chance = score_lender(lender)
        rows.append({"Lender": lender, "Approval Chance": chance, "Payout": payout, "Expected Payout": chance * payout})
    results = pd.DataFrame(rows)
    best = results.loc[results["Expected Payout"].idxmax()]
    likely_lenders = results.loc[results["Approval Chance"] >= CUTOFF, "Lender"].tolist()

    st.subheader("Recommendation")
    if likely_lenders:
        st.success(
            f"The recommended lender is: **Lender {best['Lender']}** "
            f"(approval chance {best['Approval Chance']:.1%}, expected payout \\${best['Expected Payout']:.2f})"
        )
    else:
        st.error(
            f"This applicant is **likely to be denied** at all three lenders. "
            f"The highest expected payout is still Lender {best['Lender']} (\\${best['Expected Payout']:.2f})."
        )

    st.subheader("Approval Chance by Lender")
    for col, (_, row) in zip(st.columns(3), results.iterrows()):
        verdict = "Likely approved" if row["Approval Chance"] >= CUTOFF else "Likely denied"
        col.metric(f"Lender {row['Lender']}", f"{row['Approval Chance']:.1%}")
        col.caption(f"{verdict}  \nPays \\${row['Payout']}, expected \\${row['Expected Payout']:.2f}")

    st.subheader("Expected Payout by Lender")
    st.bar_chart(results, x="Lender", y="Expected Payout", color="#D14D72")

st.divider()
st.caption("BUS 458 Final Project · Sophie Jones")
