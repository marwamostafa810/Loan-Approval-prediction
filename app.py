from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")
ASSETS = ["residential_assets_value", "commercial_assets_value",
          "luxury_assets_value", "bank_asset_value"]


def add_features(X):
    X = X.copy()
    X["total_assets"] = X[ASSETS].sum(axis=1)
    X["loan_to_income"] = X.loan_amount / X.income_annum
    X["loan_to_assets"] = X.loan_amount / X.total_assets.replace(0, float("nan"))
    X["loan_to_assets"] = X.loan_to_assets.fillna(X.loan_to_assets.median())
    X["monthly_payment_est"] = X.loan_amount / (X.loan_term * 12)
    X["payment_to_income"] = X.monthly_payment_est / (X.income_annum / 12)
    return X


@st.cache_resource
def train():
    path = Path(__file__).with_name("loan_approval_dataset.csv")
    if not path.exists():
        st.error("Put loan_approval_dataset.csv in the same folder as app.py, then reload.")
        st.stop()
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for c in ["education", "self_employed", "loan_status"]:
        df[c] = df[c].str.strip()
    df = df.drop(columns="loan_id").drop_duplicates()
    y = (df.pop("loan_status") == "Approved").astype(int)
    df["education"] = (df.education == "Graduate").astype(int)
    df["self_employed"] = (df.self_employed == "Yes").astype(int)
    train_i, test_i = train_test_split(df.index, test_size=0.2, random_state=42, stratify=y)
    col = "residential_assets_value"
    df[col] = df[col].mask(df[col] < 0)
    df[col] = df[col].fillna(df.loc[train_i, col].median())
    X = add_features(df)
    model = DecisionTreeClassifier(random_state=42).fit(X.loc[train_i], y.loc[train_i])
    accuracy = model.score(X.loc[test_i], y.loc[test_i])
    return model, X, y, accuracy


def explain(model, row):
    """The conditions this applicant passed through in the tree."""
    tree, steps = model.tree_, []
    for node in model.decision_path(row).indices:
        f = tree.feature[node]
        if f < 0:
            continue
        name, limit = row.columns[f], tree.threshold[node]
        value = row.iloc[0, f]
        sign = "≤" if value <= limit else ">"
        steps.append(f"{name.replace('_', ' ')} = {value:,.2f} {sign} {limit:,.2f}")
    return steps


model, X, y, accuracy = train()
st.title("Loan Approval Predictor")
st.caption(f"Decision Tree, {accuracy:.2%} accuracy on the held-out test set. "
           "Educational project, not a real lending decision.")
predict_tab, data_tab = st.tabs(["Check an application", "Data insights"])

with predict_tab:
    a, b, c = st.columns(3)
    with a:
        st.subheader("Applicant")
        dependents = st.number_input("Dependents", 0, 5, 2)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        employed = st.selectbox("Self employed", ["No", "Yes"])
        cibil = st.slider("CIBIL score", 300, 900, 650)
    with b:
        st.subheader("Loan")
        income = st.number_input("Annual income", 200_000, 10_000_000, 5_000_000, 100_000)
        amount = st.number_input("Loan amount", 300_000, 40_000_000, 15_000_000, 100_000)
        term = st.slider("Loan term (years)", 2, 20, 10)
    with c:
        st.subheader("Assets")
        res = st.number_input("Residential", 0, 30_000_000, 6_000_000, 100_000)
        com = st.number_input("Commercial", 0, 20_000_000, 4_000_000, 100_000)
        lux = st.number_input("Luxury", 0, 40_000_000, 14_000_000, 100_000)
        bank = st.number_input("Bank", 0, 15_000_000, 4_000_000, 100_000)

    if st.button("Check application", type="primary"):
        row = add_features(pd.DataFrame([{
            "no_of_dependents": dependents, "education": int(education == "Graduate"),
            "self_employed": int(employed == "Yes"), "income_annum": income,
            "loan_amount": amount, "loan_term": term, "cibil_score": cibil,
            "residential_assets_value": res, "commercial_assets_value": com,
            "luxury_assets_value": lux, "bank_asset_value": bank}]))[X.columns]
        if model.predict(row)[0] == 1:
            st.success("Approved")
        else:
            st.error("Rejected")
        st.write("Why the model decided this:")
        for step in explain(model, row):
            st.write("- " + step)

with data_tab:
    a, b = st.columns(2)
    with a:
        st.subheader("Applications by outcome")
        st.bar_chart(y.map({1: "Approved", 0: "Rejected"}).value_counts())
    with b:
        st.subheader("Approval rate by CIBIL score")
        bands = pd.cut(X.cibil_score, [299, 450, 550, 650, 750, 900],
                       labels=["300-450", "451-550", "551-650", "651-750", "751-900"])
        st.bar_chart(y.groupby(bands, observed=True).mean())
    st.subheader("What the model relies on")
    imp = pd.Series(model.feature_importances_, index=X.columns)
    st.bar_chart(imp[imp > 0].sort_values(ascending=False))
