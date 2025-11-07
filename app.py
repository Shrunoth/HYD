
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

st.set_page_config(page_title="Universal Bank - Personal Loan AI Dashboard", layout="wide")
st.title("🏦 Universal Bank - Personal Loan AI Dashboard")
st.markdown(
    "Use this dashboard to **understand customers**, **evaluate ML models**, and "
    "**predict Personal Loan uptake** for sharper, data-driven campaigns."
)

@st.cache_data
def load_data():
    df = pd.read_csv("UniversalBank.csv")
    return df

data = load_data()

menu = st.sidebar.radio(
    "📌 Navigate",
    ["📊 Data Insights", "🤖 Model Evaluation", "📂 Predict New Data"],
    index=0
)

# ---------------- TAB 1: DATA INSIGHTS ----------------
if menu == "📊 Data Insights":
    st.header("📊 Customer Insights & Conversion Opportunities")

    if "Personal Loan" not in data.columns:
        st.error("Column 'Personal Loan' is required for insights.")
    else:
        # 1. Income vs CCAvg vs Loan
        st.subheader("1️⃣ Income vs CCAvg by Loan Acceptance")
        fig1, ax1 = plt.subplots()
        sns.scatterplot(
            data=data,
            x="Income",
            y="CCAvg",
            hue="Personal Loan",
            ax=ax1
        )
        ax1.set_xlabel("Annual Income ($000)")
        ax1.set_ylabel("Avg Monthly Credit Card Spend ($000)")
        st.pyplot(fig1)

        # 2. Education vs Conversion Rate
        st.subheader("2️⃣ Education Level vs Personal Loan Conversion Rate")
        edu_conv = (
            data.groupby("Education")["Personal Loan"]
            .mean()
            .reset_index()
            .rename(columns={"Personal Loan": "Conversion_Rate"})
        )
        fig2, ax2 = plt.subplots()
        sns.barplot(data=edu_conv, x="Education", y="Conversion_Rate", ax=ax2)
        ax2.set_ylabel("Conversion Rate")
        st.pyplot(fig2)

        # 3. Family Size & Income vs Loan
        st.subheader("3️⃣ Family Size & Income vs Loan Uptake")
        fig3, ax3 = plt.subplots()
        sns.boxplot(
            data=data,
            x="Family",
            y="Income",
            hue="Personal Loan",
            ax=ax3
        )
        ax3.set_xlabel("Family Size")
        ax3.set_ylabel("Income ($000)")
        st.pyplot(fig3)

        # 4. Online Banking vs Loan
        st.subheader("4️⃣ Online Banking Usage vs Loan Acceptance")
        if "Online" in data.columns:
            fig4, ax4 = plt.subplots()
            sns.countplot(data=data, x="Online", hue="Personal Loan", ax=ax4)
            ax4.set_xlabel("Online Banking (0=No, 1=Yes)")
            st.pyplot(fig4)

        # 5. Correlation Heatmap
        st.subheader("5️⃣ Correlation Heatmap")
        num_cols = data.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 1:
            fig5, ax5 = plt.subplots(figsize=(10, 8))
            sns.heatmap(data[num_cols].corr(), annot=True, fmt=".2f", ax=ax5)
            st.pyplot(fig5)

# Helper to train models
def train_models(df):
    df = df.dropna(subset=["Personal Loan"])
    X = df.drop(columns=["ID", "Personal Loan"], errors="ignore")
    y = df["Personal Loan"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosted Tree": GradientBoostingClassifier(random_state=42),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        y_test_prob = model.predict_proba(X_test)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred)
        recall = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        auc = roc_auc_score(y_test, y_test_prob)
        cv_acc = cross_val_score(model, X_train, y_train, cv=kf, scoring="accuracy").mean()

        results[name] = {
            "model": model,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_train_pred": y_train_pred,
            "y_test_pred": y_test_pred,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc,
            "cv_acc": cv_acc,
        }

    return results

# ---------------- TAB 2: MODEL EVALUATION ----------------
if menu == "🤖 Model Evaluation":
    st.header("🤖 Train & Compare Decision Tree, Random Forest, GBT")

    if st.button("🚀 Run All 3 Algorithms"):
        results = train_models(data)

        # Summary table
        rows = []
        for name, r in results.items():
            rows.append({
                "Algorithm": name,
                "Training Accuracy": round(r["train_acc"], 4),
                "Testing Accuracy": round(r["test_acc"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1"], 4),
                "AUC": round(r["auc"], 4),
                "CV Accuracy (5-fold)": round(r["cv_acc"], 4),
            })
        st.subheader("📋 Performance Metrics Summary")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # ROC Curves
        st.subheader("📈 ROC Curve Comparison")
        fig_roc, ax_roc = plt.subplots()
        for name, r in results.items():
            RocCurveDisplay.from_estimator(
                r["model"], r["X_test"], r["y_test"], name=name, ax=ax_roc
            )
        st.pyplot(fig_roc)

        # Confusion Matrices (Train & Test)
        st.subheader("🧩 Confusion Matrices (Train & Test)")
        for name, r in results.items():
            st.markdown(f"**{name}**")

            # Train
            cm_tr = confusion_matrix(r["y_train"], r["model"].predict(r["X_train"]))
            fig_tr, ax_tr = plt.subplots()
            sns.heatmap(cm_tr, annot=True, fmt="d", ax=ax_tr)
            ax_tr.set_title(f"{name} - Training")
            ax_tr.set_xlabel("Predicted")
            ax_tr.set_ylabel("Actual")
            st.pyplot(fig_tr)

            # Test
            cm_te = confusion_matrix(r["y_test"], r["y_test_pred"])
            fig_te, ax_te = plt.subplots()
            sns.heatmap(cm_te, annot=True, fmt="d", ax=ax_te)
            ax_te.set_title(f"{name} - Testing")
            ax_te.set_xlabel("Predicted")
            ax_te.set_ylabel("Actual")
            st.pyplot(fig_te)

        # Feature Importances
        st.subheader("📌 Feature Importance (All Models)")
        for name, r in results.items():
            model = r["model"]
            if hasattr(model, "feature_importances_"):
                fi = pd.Series(model.feature_importances_, index=r["X_train"].columns).sort_values(ascending=False)
                fig_fi, ax_fi = plt.subplots()
                sns.barplot(x=fi.values, y=fi.index, ax=ax_fi)
                ax_fi.set_title(f"{name} - Feature Importance")
                st.pyplot(fig_fi)

# ---------------- TAB 3: PREDICT NEW DATA ----------------
if menu == "📂 Predict New Data":
    st.header("📂 Upload New Data & Predict Personal Loan")

    uploaded = st.file_uploader("Upload CSV with same structure as UniversalBank data", type=["csv"])

    if uploaded is not None:
        new_df = pd.read_csv(uploaded)
        st.write("Preview of uploaded data:")
        st.dataframe(new_df.head(), use_container_width=True)

        # Train best model (GBT) on full base data
        if "Personal Loan" in data.columns:
            base = data.dropna(subset=["Personal Loan"])
            X_base = base.drop(columns=["ID", "Personal Loan"], errors="ignore")
            y_base = base["Personal Loan"]

            best_model = GradientBoostingClassifier(random_state=42)
            best_model.fit(X_base, y_base)

            X_new = new_df.drop(columns=["ID"], errors="ignore")
            # Align to training columns
            X_new = X_new.reindex(columns=X_base.columns, fill_value=0)

            preds = best_model.predict(X_new)
            new_df["Predicted Personal Loan"] = preds

            st.success("✅ Predictions generated.")
            st.dataframe(new_df.head(), use_container_width=True)

            csv_bytes = new_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "💾 Download Predictions CSV",
                data=csv_bytes,
                file_name="predicted_personal_loan.csv",
                mime="text/csv"
            )
        else:
            st.error("Base data missing 'Personal Loan' column. Cannot train model.")
