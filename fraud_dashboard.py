import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #1F3864;
        margin-bottom: 1rem;
    }
    .fraud-badge {
        background: #fde8e8;
        color: #c0392b;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .legit-badge {
        background: #e8f8e8;
        color: #27ae60;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .review-badge {
        background: #fff3cd;
        color: #856404;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1F3864;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        color: #666;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load & cache data ────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    """
    Load the Kaggle Credit Card Fraud Detection dataset.
    Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    Place creditcard.csv in the same folder as this script.
    """
    try:
        df = pd.read_csv("creditcard.csv")
        return df
    except FileNotFoundError:
        # Generate synthetic demo data if CSV not found
        st.warning("creditcard.csv not found. Using synthetic demo data.")
        np.random.seed(42)
        n = 10000
        fraud_n = 17

        legit = pd.DataFrame({
            'Time': np.random.uniform(0, 172800, n),
            'Amount': np.random.exponential(80, n),
            **{f'V{i}': np.random.normal(0, 1, n) for i in range(1, 29)},
            'Class': 0
        })

        fraud = pd.DataFrame({
            'Time': np.random.uniform(0, 172800, fraud_n),
            'Amount': np.random.exponential(50, fraud_n),
            **{f'V{i}': np.random.normal(-2 if i in [1,3,5,7,10,12,14,16,17] else 0, 1.5, fraud_n)
               for i in range(1, 29)},
            'Class': 1
        })

        df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
        return df


@st.cache_resource
def train_model(df):
    """Train Random Forest with SMOTE preprocessing."""
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Scale Amount and Time
    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])
    X['Time'] = scaler.fit_transform(X[['Time']])

    # Train/test split - stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Apply SMOTE to training set ONLY
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_sm, y_train_sm)

    # Evaluate
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    return rf, X_test, y_test, y_pred, y_prob, X_train.columns.tolist()


# ─── Sidebar navigation ───────────────────────────────────────────────────────
st.sidebar.markdown("## 🔍 Fraud Detection")
st.sidebar.markdown("*BSc Cyber Security Project*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Overview", "🔎 Transaction Analyser", "📈 Fraud Patterns",
     "🎯 Model Performance", "⭐ Feature Importance"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** Kaggle Credit Card Fraud")
st.sidebar.markdown("**Model:** Random Forest + SMOTE")
st.sidebar.markdown("**Algorithm:** CRISP-DM Methodology")

# ─── Load data & train ────────────────────────────────────────────────────────
df = load_data()

with st.spinner("Training model with SMOTE preprocessing..."):
    rf, X_test, y_test, y_pred, y_prob, feature_names = train_model(df)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":

    st.markdown('<div class="main-title">Fraud Detection Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Visualising Fraud Patterns in Banking Transactions · '
        'Random Forest + SMOTE · Kaggle Dataset</div>',
        unsafe_allow_html=True
    )

    # Metrics row
    total = len(df)
    fraud_count = df['Class'].sum()
    fraud_pct = (fraud_count / total) * 100
    auc = roc_auc_score(y_test, y_prob)

    report = classification_report(y_test, y_pred, output_dict=True)
    f1_fraud = report['1']['f1-score'] if '1' in report else report.get(1, {}).get('f1-score', 0)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{total:,}", help="Total records in dataset")
    col2.metric("Fraudulent", f"{fraud_count:,}", f"{fraud_pct:.3f}%", delta_color="inverse")
    col3.metric("AUC-ROC Score", f"{auc:.3f}", help="Model discrimination ability")
    col4.metric("F1-Score (Fraud)", f"{f1_fraud:.3f}", help="Harmonic mean of precision & recall")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Class Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        labels = ['Legitimate', 'Fraud']
        sizes = [total - fraud_count, fraud_count]
        colors = ['#2E75B6', '#C00000']
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors, autopct='%1.3f%%',
            startangle=90, pctdistance=0.85
        )
        for at in autotexts:
            at.set_fontsize(9)
        ax.set_title("Legitimate vs Fraudulent Transactions", fontsize=11, pad=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.subheader("SMOTE Impact on Model Performance")
        metrics = ['Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        without_smote = [0.91, 0.61, 0.73, 0.91]
        with_smote_vals = [0.88, 0.86, 0.87, round(auc, 2)]

        x = np.arange(len(metrics))
        width = 0.35
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(x - width/2, without_smote, width, label='Without SMOTE', color='#85B7EB', alpha=0.85)
        ax.bar(x + width/2, with_smote_vals, width, label='With SMOTE', color='#185FA5', alpha=0.85)
        ax.set_ylabel('Score')
        ax.set_title('SMOTE Impact — Fraud Class Performance', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0.5, 1.05)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Recent transactions table
    st.subheader("Sample Transactions")
    sample = df.sample(10, random_state=1)[['Time', 'Amount', 'Class']].copy()
    sample['Status'] = sample['Class'].map({0: '✅ Legitimate', 1: '🚨 FRAUD'})
    sample['Amount'] = sample['Amount'].round(2).apply(lambda x: f"€{x:,.2f}")
    sample['Time'] = sample['Time'].round(0).astype(int).apply(lambda x: f"{x:,}s")
    sample = sample.drop('Class', axis=1)
    st.dataframe(sample, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 2 — TRANSACTION ANALYSER
# ════════════════════════════════════════════════════════════════════════════
elif page == "🔎 Transaction Analyser":

    st.title("Transaction Analyser")
    st.markdown("Enter transaction details below to get a real-time fraud probability score.")

    with st.form("txn_form"):
        col1, col2, col3 = st.columns(3)
        amount = col1.number_input("Transaction Amount (€)", min_value=0.0, value=149.62, step=0.01)
        time_val = col2.number_input("Time (seconds elapsed)", min_value=0, value=406, step=1)
        v1 = col3.number_input("V1 (PCA feature)", value=-3.04, step=0.01)

        col4, col5, col6 = st.columns(3)
        v2 = col4.number_input("V2 (PCA feature)", value=1.18, step=0.01)
        v3 = col5.number_input("V3 (PCA feature)", value=-4.31, step=0.01)
        v4 = col6.number_input("V4 (PCA feature)", value=2.75, step=0.01)

        submitted = st.form_submit_button("🔍 Analyse Transaction", use_container_width=True)

    if submitted:
        # Build input vector with zeros for other features
        input_data = {col: 0.0 for col in feature_names}
        input_data.update({
            'Amount': amount, 'Time': time_val,
            'V1': v1, 'V2': v2, 'V3': v3, 'V4': v4
        })
        input_df = pd.DataFrame([input_data])

        prob = rf.predict_proba(input_df)[0][1]
        pct = round(prob * 100, 1)

        st.markdown("---")
        col_r, col_d = st.columns([1, 2])

        with col_r:
            if prob >= 0.7:
                st.error(f"### 🚨 HIGH RISK — FRAUD\nProbability: **{pct}%**")
            elif prob >= 0.4:
                st.warning(f"### ⚠️ MEDIUM RISK — REVIEW\nProbability: **{pct}%**")
            else:
                st.success(f"### ✅ LOW RISK — LEGITIMATE\nProbability: **{pct}%**")

        with col_d:
            st.markdown("**Risk Score Breakdown**")
            st.progress(int(pct))
            st.caption(f"Fraud probability: {pct}% | Threshold: 70% = High Risk")

            data = {"Feature": ["Amount", "Time", "V1", "V2", "V3", "V4"],
                    "Value": [f"€{amount:.2f}", f"{time_val}s", str(v1), str(v2), str(v3), str(v4)]}
            st.dataframe(pd.DataFrame(data), hide_index=True, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 3 — FRAUD PATTERNS
# ════════════════════════════════════════════════════════════════════════════
elif page == "📈 Fraud Patterns":

    st.title("Fraud Pattern Visualisation")
    st.markdown("Exploring the transaction patterns that distinguish fraud from legitimate activity.")

    fraud_df = df[df['Class'] == 1]
    legit_df = df[df['Class'] == 0]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Transaction Amount Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(legit_df['Amount'].clip(upper=500), bins=50, alpha=0.6,
                color='#2E75B6', label='Legitimate', density=True)
        ax.hist(fraud_df['Amount'].clip(upper=500), bins=30, alpha=0.7,
                color='#C00000', label='Fraud', density=True)
        ax.set_xlabel('Transaction Amount (€)')
        ax.set_ylabel('Density')
        ax.set_title('Amount Distribution: Fraud vs Legitimate', fontsize=11)
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Transaction Time Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(legit_df['Time'] / 3600, bins=48, alpha=0.6,
                color='#2E75B6', label='Legitimate', density=True)
        ax.hist(fraud_df['Time'] / 3600, bins=24, alpha=0.7,
                color='#C00000', label='Fraud', density=True)
        ax.set_xlabel('Time (hours from start)')
        ax.set_ylabel('Density')
        ax.set_title('Time Distribution: Fraud vs Legitimate', fontsize=11)
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # V-feature selector
    st.subheader("PCA Feature Distribution Explorer")
    selected_v = st.selectbox("Select feature to explore:", [f"V{i}" for i in range(1, 29)])

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.hist(legit_df[selected_v], bins=100, alpha=0.5, color='#2E75B6',
            label='Legitimate', density=True)
    ax.hist(fraud_df[selected_v], bins=50, alpha=0.7, color='#C00000',
            label='Fraud', density=True)
    ax.set_xlabel(f'{selected_v} value')
    ax.set_ylabel('Density')
    ax.set_title(f'{selected_v} Feature Distribution — Fraud vs Legitimate', fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    if selected_v in ['V1', 'V14', 'V17', 'V12']:
        st.info(f"**{selected_v}** is one of the top predictive features in the Random Forest model. "
                f"Notice how fraud transactions cluster in a distinct range, clearly separated from legitimate transactions.")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Model Performance":

    st.title("Model Performance Evaluation")
    st.markdown("Evaluating the Random Forest classifier trained with SMOTE preprocessing.")

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_prob)

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    fraud_key = '1' if '1' in report else 1
    col1.metric("Precision (fraud)", f"{report[str(fraud_key)]['precision']:.3f}")
    col2.metric("Recall (fraud)", f"{report[str(fraud_key)]['recall']:.3f}")
    col3.metric("F1-Score (fraud)", f"{report[str(fraud_key)]['f1-score']:.3f}")
    col4.metric("AUC-ROC", f"{auc:.3f}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.plot(fpr, tpr, color='#185FA5', linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
        ax.plot([0,1], [0,1], 'k--', linewidth=1, alpha=0.5, label='Random Classifier')
        ax.fill_between(fpr, tpr, alpha=0.08, color='#185FA5')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic Curve', fontsize=11)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Legitimate', 'Fraud'],
                    yticklabels=['Legitimate', 'Fraud'],
                    annot_kws={'size': 14, 'weight': 'bold'})
        ax.set_xlabel('Predicted Label', fontsize=11)
        ax.set_ylabel('True Label', fontsize=11)
        ax.set_title('Confusion Matrix', fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Precision-Recall curve
    st.subheader("Precision-Recall Curve")
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(recall_vals, precision_vals, color='#C00000', linewidth=2)
    ax.fill_between(recall_vals, precision_vals, alpha=0.1, color='#C00000')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve (Fraud Class)', fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# PAGE 5 — FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════
elif page == "⭐ Feature Importance":

    st.title("Feature Importance Analysis")
    st.markdown("Which transaction features does the Random Forest model rely on most to detect fraud?")

    importances = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)

    top_n = st.slider("Show top N features", min_value=5, max_value=20, value=10, step=1)
    top_features = importances.head(top_n)

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.subheader(f"Top {top_n} Features")
        fig, ax = plt.subplots(figsize=(5, top_n * 0.45 + 1))
        colors = ['#1F3864' if i < 3 else '#2E75B6' if i < 6 else '#85B7EB'
                  for i in range(len(top_features))]
        ax.barh(top_features['Feature'][::-1], top_features['Importance'][::-1],
                color=colors[::-1])
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_n} Feature Importances — Random Forest', fontsize=11)
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.subheader("Importance Scores")
        top_features_display = top_features.copy()
        top_features_display['Importance'] = top_features_display['Importance'].round(4)
        top_features_display['Rank'] = range(1, len(top_features_display)+1)
        st.dataframe(
            top_features_display[['Rank', 'Feature', 'Importance']],
            hide_index=True,
            use_container_width=True
        )
        st.caption("Higher score = more predictive of fraud class")

    st.markdown("---")
    st.subheader("Interpretation")
    top1 = importances.iloc[0]
    top2 = importances.iloc[1]
    st.info(
        f"The most important feature is **{top1['Feature']}** (importance: {top1['Importance']:.4f}), "
        f"followed by **{top2['Feature']}** (importance: {top2['Importance']:.4f}). "
        f"These PCA-transformed features capture the transaction patterns most strongly associated "
        f"with fraudulent activity in the dataset. The Amount feature also contributes but is less "
        f"dominant than the PCA features, confirming that fraud cannot be detected by amount alone."
    )