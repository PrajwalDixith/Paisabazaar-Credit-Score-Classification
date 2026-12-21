import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Page configuration
st.set_page_config(
    page_title="Paisabazaar Credit Score Classifier",
    layout="wide"
)

# ---------- Load Data & Model (Cached for Speed) ----------
@st.cache_data
def load_data(path: str = "dataset-2.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Occupation"] = df["Occupation"].str.replace("_", " ", regex=False)
    df["Payment_of_Min_Amount"] = df["Payment_of_Min_Amount"].replace({"NM": "Not Mentioned"})
    df["Credit_History_Years"] = (df["Credit_History_Age"] / 12).round(1)
    df["Debt_to_Income_Ratio"] = (df["Outstanding_Debt"] / df["Annual_Income"]).round(4)
    return df

@st.cache_resource
def load_artifacts():
    model = joblib.load("paisabazaar_credit_score_model.joblib")
    scaler = joblib.load("credit_score_scaler.joblib")
    return model, scaler

# ---------- Sidebar Navigation ----------
st.sidebar.title("Paisabazaar ML App")
page = st.sidebar.radio(
    "Navigate",
    ["Major EDA Charts", "Credit Score Predictor"]
)
st.sidebar.markdown("---")
st.sidebar.info(
    "**Model:** Random Forest (Tuned)\n\n"
    "**Test Accuracy:** `83.12%` | **Macro F1:** `0.8260`\n\n"
    "**Macro Precision:** `0.8149` | **Macro Recall:** `0.8404`\n\n"
    "**Dataset:** 100,000 rows | 12,500 customers (8 months)\n\n"
    "**Target:** `Poor`, `Standard`, `Good`"
)

# ==========================================================
# PAGE 1: MAJOR EDA CHARTS
# ==========================================================
if page == "Major EDA Charts":
    st.title("Paisabazaar Credit Score — Insights Dashboard")

    try:
        df = load_data("dataset-2.csv")
    except FileNotFoundError:
        st.error(
            "`dataset-2.csv` not found in the current folder. "
            "Update the path in `load_data()` or copy the CSV next to `app.py`."
        )
        st.stop()

    # KPI Row
    total = len(df)
    pct_std = (df["Credit_Score"] == "Standard").mean() * 100
    pct_poor = (df["Credit_Score"] == "Poor").mean() * 100
    pct_good = (df["Credit_Score"] == "Good").mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records", f"{total:,}")
    c2.metric("Unique Customers", f"{df['Customer_ID'].nunique():,}")
    c3.metric("Standard Share", f"{pct_std:.2f}%")
    c4.metric("Poor Share", f"{pct_poor:.2f}%")
    c5.metric("Good Share", f"{pct_good:.2f}%")

    st.markdown("---")

    # Row 1: Credit Score Distribution & Credit Mix
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Credit Score Class Distribution (%)")
        counts = df["Credit_Score"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = sns.barplot(
            x=counts.index, y=(counts.values / total) * 100,
            palette="Set2", ax=ax
        )
        for bar, count in zip(bars.patches, counts.values):
            pct = (count / total) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{pct:.2f}%\n({count:,})", ha="center", va="bottom",
                fontsize=9, fontweight="bold"
            )
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("Credit Score")
        ax.set_ylim(0, 66)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("2. Credit Mix vs. Credit Score (%)")
        ct_mix = pd.crosstab(df["Credit_Mix"], df["Credit_Score"], normalize="index") * 100
        fig, ax = plt.subplots(figsize=(6, 4))
        ct_mix[["Poor", "Standard", "Good"]].plot(
            kind="bar", stacked=True,
            color=["Red", "Orange", "Blue"], ax=ax
        )
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("Credit Mix")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Credit Score", bbox_to_anchor=(1.02, 1))
        plt.tight_layout()
        st.pyplot(fig)

    # Row 2: Payment of Min Amount & Outstanding Debt
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("3. Payment of Min Amount vs. Credit Score (%)")
        ct_min = pd.crosstab(df["Payment_of_Min_Amount"], df["Credit_Score"], normalize="index") * 100
        fig, ax = plt.subplots(figsize=(6, 4))
        ct_min[["Poor", "Standard", "Good"]].plot(
            kind="bar", stacked=True,
            color=["Red", "Orange", "Blue"], ax=ax
        )
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("Payment of Minimum Amount")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Credit Score", bbox_to_anchor=(1.02, 1))
        plt.tight_layout()
        st.pyplot(fig)

    with col4:
        st.subheader("4. Outstanding Debt by Credit Score")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            x="Credit_Score", y="Outstanding_Debt", data=df,
            order=["Poor", "Standard", "Good"],
            palette=["Red", "Orange", "Blue"], ax=ax
        )
        ax.set_xlabel("Credit Score")
        ax.set_ylabel("Outstanding Debt")
        plt.tight_layout()
        st.pyplot(fig)

    # Row 3: Delay from Due Date & Credit Mix x Min Payment Heatmap
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("5. Payment Delay (Days) by Credit Score")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            x="Credit_Score", y="Delay_from_due_date", data=df,
            order=["Poor", "Standard", "Good"],
            palette=["Red", "Orange", "Blue"], ax=ax
        )
        ax.set_xlabel("Credit Score")
        ax.set_ylabel("Delay from Due Date (Days)")
        plt.tight_layout()
        st.pyplot(fig)

    with col6:
        st.subheader("6. % Poor Score: Credit Mix × Min Payment")
        pivot_poor = (
            pd.crosstab(
                [df["Credit_Mix"], df["Payment_of_Min_Amount"]],
                df["Credit_Score"], normalize="index"
            )["Poor"] * 100
        ).unstack()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(
            pivot_poor, annot=True, fmt=".1f", cmap="Reds",
            linewidths=0.5, cbar_kws={"label": "% Poor"}, ax=ax
        )
        ax.set_xlabel("Payment of Minimum Amount")
        ax.set_ylabel("Credit Mix")
        plt.tight_layout()
        st.pyplot(fig)

    # Row 4: Loans vs Debt & Interest Rate (Dual Axis)
    st.subheader("7. Avg Outstanding Debt & Interest Rate by Number of Loans")
    loan_summary = df.groupby("Num_of_Loan")[["Outstanding_Debt", "Interest_Rate"]].mean().reset_index()
    fig, ax1 = plt.subplots(figsize=(10, 4))
    sns.barplot(x="Num_of_Loan", y="Outstanding_Debt", data=loan_summary, color="steelblue", alpha=0.8, ax=ax1)
    ax1.set_xlabel("Number of Active Loans")
    ax1.set_ylabel("Average Outstanding Debt", color="steelblue")
    ax2 = ax1.twinx()
    sns.lineplot(
        x=range(len(loan_summary)), y="Interest_Rate", data=loan_summary,
        color="crimson", marker="o", linewidth=2.5, ax=ax2
    )
    ax2.set_ylabel("Average Interest Rate (%)", color="crimson")
    plt.tight_layout()
    st.pyplot(fig)

# ==========================================================
# PAGE 2: ML MODEL PREDICTOR
# ==========================================================
else:
    st.title("Credit Score Classification Predictor")
    st.write("Enter a customer's financial details below to predict their **Credit Score** tier.")

    try:
        model, scaler = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Saved model or scaler not found! Make sure "
            "`paisabazaar_credit_score_model.joblib` and `credit_score_scaler.joblib` "
            "are in the same folder as `app.py`."
        )
        st.stop()

    occupations = [
        "Accountant", "Architect", "Developer", "Doctor", "Engineer",
        "Entrepreneur", "Journalist", "Lawyer", "Manager", "Mechanic",
        "Media Manager", "Musician", "Scientist", "Teacher", "Writer"
    ]

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            month = st.slider("Month (1–8)", 1, 8, 4)
            age = st.number_input("Age", min_value=14, max_value=100, value=33)
            occupation = st.selectbox("Occupation", occupations)
            annual_income = st.number_input("Annual Income ($)", min_value=1000.0, value=50000.0, step=1000.0)
            monthly_balance = st.number_input("Monthly Balance ($)", min_value=0.0, value=350.0, step=10.0)
            amount_invested = st.number_input("Amount Invested Monthly ($)", min_value=0.0, value=60.0, step=10.0)

        with col2:
            num_bank_accounts = st.number_input("Num Bank Accounts", min_value=0, max_value=20, value=4)
            num_credit_card = st.number_input("Num Credit Cards", min_value=0, max_value=20, value=5)
            interest_rate = st.number_input("Interest Rate (%)", min_value=1, max_value=50, value=12)
            num_of_loan = st.number_input("Num of Active Loans", min_value=0, max_value=20, value=2)
            total_emi = st.number_input("Total EMI per Month ($)", min_value=0.0, value=80.0, step=10.0)
            outstanding_debt = st.number_input("Outstanding Debt ($)", min_value=0.0, value=1000.0, step=50.0)

        with col3:
            delay_days = st.number_input("Delay from Due Date (Days)", min_value=0, max_value=100, value=15)
            num_delayed = st.number_input("Num of Delayed Payments", min_value=0, max_value=50, value=10)
            changed_credit_limit = st.number_input("Changed Credit Limit (%)", min_value=0.0, max_value=50.0, value=8.0, step=0.5)
            num_inquiries = st.number_input("Num Credit Inquiries", min_value=0, max_value=30, value=4)
            credit_util = st.number_input("Credit Utilization Ratio (%)", min_value=0.0, max_value=100.0, value=32.0, step=0.5)
            credit_hist_months = st.number_input("Credit History Age (Months)", min_value=1, max_value=600, value=220)

        st.markdown("##### Credit Behavior")
        b1, b2, b3, b4 = st.columns(4)
        credit_mix = b1.selectbox("Credit Mix", ["Bad", "Standard", "Good"], index=1)
        min_payment = b2.selectbox("Payment of Min Amount", ["No", "Not Mentioned", "Yes"], index=1)
        spending_level = b3.selectbox("Spending Level", ["Low", "High"], index=0)
        payment_value = b4.selectbox("Payment Value", ["Small", "Medium", "Large"], index=1)

        submitted = st.form_submit_button("Predict Credit Score", use_container_width=True)

    if submitted:
        # Derive engineered features
        credit_history_years = round(credit_hist_months / 12, 1)
        debt_to_income = round(outstanding_debt / annual_income, 4)
        emi_to_income = round((total_emi * 12) / annual_income, 4)

        # Build single-row dictionary matching training features
        input_data = {
            "Month": month,
            "Age": age,
            "Annual_Income": annual_income,
            "Num_Bank_Accounts": num_bank_accounts,
            "Num_Credit_Card": num_credit_card,
            "Interest_Rate": interest_rate,
            "Num_of_Loan": num_of_loan,
            "Delay_from_due_date": delay_days,
            "Num_of_Delayed_Payment": num_delayed,
            "Changed_Credit_Limit": changed_credit_limit,
            "Num_Credit_Inquiries": num_inquiries,
            "Credit_Mix": {"Bad": 0, "Standard": 1, "Good": 2}[credit_mix],
            "Outstanding_Debt": outstanding_debt,
            "Credit_Utilization_Ratio": credit_util,
            "Total_EMI_per_month": total_emi,
            "Amount_invested_monthly": amount_invested,
            "Monthly_Balance": monthly_balance,
            "Spending_Level": {"Low": 0, "High": 1}[spending_level],
            "Payment_Value": {"Small": 0, "Medium": 1, "Large": 2}[payment_value],
            "Credit_History_Years": credit_history_years,
            "Debt_to_Income_Ratio": debt_to_income,
            "EMI_to_Income_Ratio": emi_to_income,
            f"Occupation_{occupation}": 1,
            f"Payment_of_Min_Amount_{min_payment}": 1,
        }

        input_df = pd.DataFrame([input_data])

        # Apply log1p transformation to the exact skewed columns used in training
        for col in ["Annual_Income", "Total_EMI_per_month", "Debt_to_Income_Ratio", "EMI_to_Income_Ratio"]:
            input_df[col] = np.log1p(input_df[col])

        # Align column names & order to match the fitted StandardScaler (fills missing dummies with 0)
        expected_cols = list(scaler.feature_names_in_)
        input_df = input_df.reindex(columns=expected_cols, fill_value=0)

        # Scale & predict
        input_scaled = scaler.transform(input_df)
        pred_class = int(model.predict(input_scaled)[0])
        probs = model.predict_proba(input_scaled)[0]

        label_map = {0: "Poor", 1: "Standard", 2: "Good"}
        pred_label = label_map[pred_class]

        st.markdown("---")
        res_col, prob_col = st.columns([1, 1.2])

        with res_col:
            st.subheader("Prediction Result")
            if pred_label == "Good":
                st.success(f"### Predicted Credit Score: **{pred_label}** ")
            elif pred_label == "Standard":
                st.warning(f"### Predicted Credit Score: **{pred_label}** ")
            else:
                st.error(f"### Predicted Credit Score: **{pred_label}** ")

            st.caption(
                f"Computed Ratios — **Credit History:** {credit_history_years} yrs | "
                f"**Debt/Income:** {debt_to_income:.2%} | **EMI/Income:** {emi_to_income:.2%}"
            )

        with prob_col:
            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame({
                "Credit Score": ["Poor", "Standard", "Good"],
                "Probability (%)": [probs[0] * 100, probs[1] * 100, probs[2] * 100]
            })
            fig, ax = plt.subplots(figsize=(5, 2.8))
            bars = sns.barplot(
                x="Credit Score", y="Probability (%)", data=prob_df,
                palette=["Red", "Orange", "Blue"], ax=ax
            )
            for bar in bars.patches:
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom", fontweight="bold"
                )
            ax.set_ylim(0, 110)
            plt.tight_layout()
            st.pyplot(fig)