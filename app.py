
import os
import io
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Kickstarter AI Intelligence",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

FEATURE_COLUMNS = [
    "duration_days",
    "log_goal",
    "launch_month",
    "launch_dow",
    "title_len",
    "title_words",
    "Category",
    "Country"
]

MONTHS = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

DAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

# ============================================================
# 2. STYLING
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stMetric"] {
    background: #16243A;
    border: 1px solid #293D59;
    padding: 17px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: #A9B9CE !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

.hero {
    background: linear-gradient(120deg, #172B4D, #1D4ED8);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #315AAB;
    margin-bottom: 24px;
}

.hero-title {
    color: white;
    font-size: 30px;
    font-weight: 800;
}

.hero-subtitle {
    color: #DCE9FF;
    font-size: 14px;
    margin-top: 8px;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

hr {
    border-color: #293A54;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource
def load_artifact(path, modified_time):
    return joblib.load(path)


if not os.path.exists(MODEL_PATH):
    st.error("model.joblib not found. Run python train.py first.")
    st.stop()

try:
    artifact = load_artifact(
        MODEL_PATH,
        os.path.getmtime(MODEL_PATH)
    )

    model = artifact["model"]
    categories = artifact["categories"]
    countries = artifact["countries"]
    metrics = artifact["metrics"]

    category_rates = artifact["category_success_rates"]
    feature_importance = artifact["feature_importance"]
    model_name = artifact["model_name"]

except Exception as error:
    st.error(f"Unable to load model artifact: {error}")
    st.info("Run the upgraded train.py before starting the application.")
    st.stop()


# ============================================================
# 4. SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def build_features(
    title,
    category,
    country,
    goal,
    duration,
    month,
    day
):
    """Convert campaign inputs into the training feature format."""

    title = str(title).strip()

    if not title:
        raise ValueError("Campaign title cannot be empty.")

    if category not in categories:
        raise ValueError("Unsupported campaign category.")

    if country not in countries:
        raise ValueError("Unsupported campaign country.")

    if not np.isfinite(float(goal)) or float(goal) <= 0:
        raise ValueError("Funding goal must be greater than zero.")

    if int(duration) <= 0:
        raise ValueError("Duration must be positive.")

    if not 1 <= int(month) <= 12:
        raise ValueError("Invalid launch month.")

    if not 0 <= int(day) <= 6:
        raise ValueError("Invalid launch weekday.")

    return pd.DataFrame([{
        "duration_days": int(duration),
        "log_goal": np.log1p(float(goal)),
        "launch_month": int(month),
        "launch_dow": int(day),
        "title_len": len(title),
        "title_words": len(title.split()),
        "Category": str(category),
        "Country": str(country)
    }], columns=FEATURE_COLUMNS)


def predict_campaign(features):
    """Return success and failure probabilities."""

    probabilities = model.predict_proba(features)[0]

    success_index = list(model.classes_).index(1)
    failure_index = list(model.classes_).index(0)

    success_probability = float(probabilities[success_index])
    failure_probability = float(probabilities[failure_index])

    prediction = int(
        model.predict(features)[0]
    )

    return {
        "success_probability": success_probability,
        "failure_probability": failure_probability,
        "prediction": prediction
    }


def make_campaign_record(
    title,
    category,
    country,
    goal,
    duration,
    month,
    day
):
    """Build features and return a complete prediction record."""

    features = build_features(
        title,
        category,
        country,
        goal,
        duration,
        month,
        day
    )

    result = predict_campaign(features)

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "title": str(title).strip(),
        "category": category,
        "country": country,
        "goal": float(goal),
        "duration": int(duration),
        "month": MONTHS[int(month) - 1],
        "day": DAYS[int(day)],
        "success_probability": result["success_probability"],
        "failure_probability": result["failure_probability"],
        "prediction": (
            "Successful" if result["prediction"] == 1 else "Failed"
        )
    }


def add_to_history(records):
    """Add completed predictions to session history."""

    st.session_state.prediction_history.extend(records)


def make_probability_chart(success, failure):
    chart_data = pd.DataFrame({
        "Outcome": ["Success", "Failure"],
        "Probability": [success * 100, failure * 100]
    })

    fig = px.bar(
        chart_data,
        x="Outcome",
        y="Probability",
        color="Outcome",
        text="Probability",
        color_discrete_map={
            "Success": "#22C55E",
            "Failure": "#EF4444"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig.update_layout(
        height=330,
        showlegend=False,
        plot_bgcolor="#111C2E",
        paper_bgcolor="#0B1120",
        font_color="#E5E7EB",
        yaxis=dict(
            range=[0, 110],
            gridcolor="#293A54",
            title="Probability (%)"
        )
    )

    return fig


def record_to_csv(records):
    return pd.DataFrame(records).to_csv(index=False).encode("utf-8")


def parse_month(value):
    if isinstance(value, (int, float)) and not pd.isna(value):
        month = int(value)
    else:
        value = str(value).strip()
        month = (
            MONTHS.index(value.title()) + 1
            if value.title() in MONTHS
            else int(value)
        )

    if not 1 <= month <= 12:
        raise ValueError("Month must be 1-12 or a valid month name.")

    return month


def parse_day(value):
    if isinstance(value, (int, float)) and not pd.isna(value):
        day = int(value)
    else:
        value = str(value).strip().title()
        day = DAYS.index(value) if value in DAYS else int(value)

    if not 0 <= day <= 6:
        raise ValueError("Weekday must be 0-6 or a valid weekday name.")

    return day


def validate_batch_columns(data):
    required = [
        "title",
        "category",
        "country",
        "goal",
        "duration",
        "launch_month",
        "launch_day"
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"CSV is missing these columns: {sorted(missing)}"
        )


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("## 🚀 Kickstarter AI")
    st.caption("CAMPAIGN INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Campaign Predictor",
            "Batch Prediction",
            "Compare Campaigns",
            "Category Analytics",
            "Model Insights"
        ]
    )

    st.divider()

    st.markdown("### Model Status")
    st.success("Model loaded")

    st.caption(f"Selected model: {model_name}")
    st.caption(f"Categories: {len(categories)}")
    st.caption(f"Countries: {len(countries)}")
    st.caption(f"History records: {len(st.session_state.prediction_history)}")

    st.divider()

    st.markdown("### Quick Guide")
    st.caption("Predict individual campaigns, upload CSV files, compare scenarios and inspect model performance.")

    st.divider()

    if st.button("Clear Prediction History", use_container_width=True):
        st.session_state.prediction_history = []
        st.session_state.last_prediction = None
        st.rerun()


# ============================================================
# 7. HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">Kickstarter Campaign Intelligence</div>
    <div class="hero-subtitle">
        Machine learning powered crowdfunding analysis,
        prediction and campaign comparison.
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. CAMPAIGN PREDICTOR
# ============================================================

if page == "Campaign Predictor":

    st.title("🎯 Campaign Success Predictor")

    st.write("Enter campaign details to estimate its probability of success.")

    with st.form("campaign_form"):

        st.subheader("Campaign Information")

        col1, col2 = st.columns(2)

        with col1:
            title = st.text_input(
                "Campaign Title",
                placeholder="Smart AI Powered Watch"
            )

            category = st.selectbox(
                "Category",
                categories
            )

            country = st.selectbox(
                "Country",
                countries
            )

        with col2:
            goal = st.number_input(
                "Funding Goal (USD)",
                min_value=1.0,
                value=10000.0,
                step=500.0
            )

            duration = st.slider(
                "Campaign Duration (Days)",
                min_value=1,
                max_value=84,
                value=30
            )

        st.divider()
        st.subheader("Launch Schedule")

        col3, col4 = st.columns(2)

        with col3:
            month_name = st.selectbox("Launch Month", MONTHS, index=5)

        with col4:
            day_name = st.selectbox("Launch Weekday", DAYS, index=2)

        submitted = st.form_submit_button(
            "🚀 Predict Campaign",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:
            record = make_campaign_record(
                title,
                category,
                country,
                goal,
                duration,
                MONTHS.index(month_name) + 1,
                DAYS.index(day_name)
            )

            add_to_history([record])
            st.session_state.last_prediction = record

            st.success("Prediction generated successfully.")

        except Exception as error:
            st.error(str(error))

    result = st.session_state.last_prediction

    if result:

        st.divider()
        st.subheader("📊 Prediction Report")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Success Probability",
            f"{result['success_probability'] * 100:.2f}%"
        )

        c2.metric(
            "Failure Probability",
            f"{result['failure_probability'] * 100:.2f}%"
        )

        c3.metric(
            "Predicted Outcome",
            result["prediction"]
        )

        if result["prediction"] == "Successful":
            st.success("The model predicts a higher probability of success.")
        else:
            st.warning("The model predicts a higher probability of failure.")

        left, right = st.columns([1.2, 1])

        with left:
            st.plotly_chart(
                make_probability_chart(
                    result["success_probability"],
                    result["failure_probability"]
                ),
                use_container_width=True
            )

        with right:
            st.markdown("### Campaign Details")

            st.write(f"**Title:** {result['title']}")
            st.write(f"**Category:** {result['category']}")
            st.write(f"**Country:** {result['country']}")
            st.write(f"**Goal:** ${result['goal']:,.2f}")
            st.write(f"**Duration:** {result['duration']} days")
            st.write(f"**Launch:** {result['month']}, {result['day']}")

            rate = category_rates.get(result["category"])

            st.metric(
                "Historical Category Success Rate",
                f"{rate:.2f}%" if rate is not None else "N/A"
            )

        st.caption(
            "These are model-estimated probabilities, not guarantees. "
            "The model was trained on 2012–2013 campaigns."
        )


# ============================================================
# 9. BATCH PREDICTION
# ============================================================

elif page == "Batch Prediction":

    st.title("📂 Batch Campaign Prediction")

    st.write(
        "Upload a CSV file to generate predictions for multiple campaigns."
    )

    template = pd.DataFrame([{
        "title": "Smart AI Watch",
        "category": categories[0],
        "country": countries[0],
        "goal": 10000,
        "duration": 30,
        "launch_month": "June",
        "launch_day": "Wednesday"
    }])

    st.download_button(
        "Download CSV Template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="kickstarter_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload campaign CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:
            batch_df = pd.read_csv(uploaded_file)
            validate_batch_columns(batch_df)

            st.write("Uploaded records:", len(batch_df))
            st.dataframe(batch_df.head(10), use_container_width=True)

            if st.button("Generate Batch Predictions", type="primary"):

                successful_records = []
                errors = []

                progress = st.progress(0)

                for index, row in batch_df.iterrows():

                    try:
                        month = parse_month(row["launch_month"])
                        day = parse_day(row["launch_day"])

                        record = make_campaign_record(
                            row["title"],
                            row["category"],
                            row["country"],
                            float(row["goal"]),
                            int(row["duration"]),
                            month,
                            day
                        )

                        successful_records.append(record)

                    except Exception as error:
                        errors.append({
                            "row": int(index) + 1,
                            "error": str(error)
                        })

                    progress.progress((index + 1) / len(batch_df))

                if successful_records:

                    add_to_history(successful_records)

                    output = pd.DataFrame(successful_records)

                    st.success(
                        f"Completed {len(successful_records)} predictions."
                    )

                    st.dataframe(output, use_container_width=True)

                    st.download_button(
                        "Download Predictions CSV",
                        record_to_csv(successful_records),
                        file_name="kickstarter_predictions.csv",
                        mime="text/csv"
                    )

                if errors:
                    st.warning(f"{len(errors)} records could not be processed.")
                    st.dataframe(pd.DataFrame(errors), use_container_width=True)

        except Exception as error:
            st.error(f"CSV processing error: {error}")


# ============================================================
# 10. CAMPAIGN COMPARISON
# ============================================================

elif page == "Compare Campaigns":

    st.title("⚖️ Campaign Scenario Comparison")

    st.write(
        "Compare two campaigns using the same trained model."
    )

    col_a, col_b = st.columns(2)

    def campaign_inputs(prefix, column):

        with column:

            st.subheader(prefix)

            title = st.text_input(
                f"{prefix} Title",
                value=f"{prefix} Campaign",
                key=f"{prefix}_title"
            )

            category = st.selectbox(
                f"{prefix} Category",
                categories,
                key=f"{prefix}_category"
            )

            country = st.selectbox(
                f"{prefix} Country",
                countries,
                key=f"{prefix}_country"
            )

            goal = st.number_input(
                f"{prefix} Funding Goal",
                min_value=1.0,
                value=10000.0,
                key=f"{prefix}_goal"
            )

            duration = st.slider(
                f"{prefix} Duration",
                1, 84, 30,
                key=f"{prefix}_duration"
            )

            month = st.selectbox(
                f"{prefix} Launch Month",
                MONTHS,
                key=f"{prefix}_month"
            )

            day = st.selectbox(
                f"{prefix} Launch Day",
                DAYS,
                key=f"{prefix}_day"
            )

            return {
                "title": title,
                "category": category,
                "country": country,
                "goal": goal,
                "duration": duration,
                "month": MONTHS.index(month) + 1,
                "day": DAYS.index(day)
            }

    campaign_a = campaign_inputs("Campaign A", col_a)
    campaign_b = campaign_inputs("Campaign B", col_b)

    if st.button("Compare Campaigns", type="primary", use_container_width=True):

        try:

            result_a = make_campaign_record(
                campaign_a["title"],
                campaign_a["category"],
                campaign_a["country"],
                campaign_a["goal"],
                campaign_a["duration"],
                campaign_a["month"],
                campaign_a["day"]
            )

            result_b = make_campaign_record(
                campaign_b["title"],
                campaign_b["category"],
                campaign_b["country"],
                campaign_b["goal"],
                campaign_b["duration"],
                campaign_b["month"],
                campaign_b["day"]
            )

            comparison = pd.DataFrame([
                {
                    "Campaign": "Campaign A",
                    "Title": result_a["title"],
                    "Category": result_a["category"],
                    "Goal": result_a["goal"],
                    "Success Probability": result_a["success_probability"] * 100
                },
                {
                    "Campaign": "Campaign B",
                    "Title": result_b["title"],
                    "Category": result_b["category"],
                    "Goal": result_b["goal"],
                    "Success Probability": result_b["success_probability"] * 100
                }
            ])

            st.divider()
            st.subheader("Comparison Results")

            st.dataframe(comparison, use_container_width=True)

            fig = px.bar(
                comparison,
                x="Campaign",
                y="Success Probability",
                color="Campaign",
                text="Success Probability"
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside"
            )

            fig.update_layout(
                height=350,
                yaxis=dict(range=[0, 110]),
                plot_bgcolor="#111C2E",
                paper_bgcolor="#0B1120",
                font_color="#E5E7EB"
            )

            st.plotly_chart(fig, use_container_width=True)

            difference = abs(
                result_a["success_probability"] -
                result_b["success_probability"]
            ) * 100

            st.metric(
                "Probability Difference",
                f"{difference:.2f} percentage points"
            )

            add_to_history([result_a, result_b])

        except Exception as error:
            st.error(str(error))


# ============================================================
# 11. CATEGORY ANALYTICS
# ============================================================

elif page == "Category Analytics":

    st.title("📈 Category Analytics")

    chart_df = pd.DataFrame(
        list(category_rates.items()),
        columns=["Category", "Success Rate"]
    ).sort_values("Success Rate", ascending=False)

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Categories", len(chart_df))

    c2.metric(
        "Highest Success Rate",
        f"{chart_df['Success Rate'].max():.2f}%"
    )

    c3.metric(
        "Lowest Success Rate",
        f"{chart_df['Success Rate'].min():.2f}%"
    )

    st.divider()

    st.subheader("Historical Success Rate by Category")

    fig = px.bar(
        chart_df.sort_values("Success Rate"),
        x="Success Rate",
        y="Category",
        orientation="h",
        text="Success Rate",
        color="Success Rate",
        color_continuous_scale="Blues"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        height=600,
        plot_bgcolor="#111C2E",
        paper_bgcolor="#0B1120",
        font_color="#E5E7EB",
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category Data")

    st.dataframe(
        chart_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are descriptive historical rates, not individual campaign predictions."
    )


# ============================================================
# 12. MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":

    st.title("🧠 Model Performance & Insights")

    st.caption(f"Selected classifier: {model_name}")

    # Performance metrics
    st.subheader("Evaluation Metrics")

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    c3.metric("F1-score", f"{metrics['f1_score']:.4f}")

    c4, c5, c6 = st.columns(3)

    c4.metric("Precision", f"{metrics['precision']:.4f}")
    c5.metric("Recall", f"{metrics['recall']:.4f}")
    c6.metric(
        "Cross-validation ROC-AUC",
        f"{metrics['cv_roc_auc']:.4f}"
    )

    st.divider()

    # Cross-validation comparison
    st.subheader("Model Comparison")

    cv_results = artifact["cv_results"]

    cv_df = pd.DataFrame([
        {
            "Model": name,
            "Mean ROC-AUC": result["mean_roc_auc"],
            "Standard Deviation": result["std_roc_auc"]
        }
        for name, result in cv_results.items()
    ])

    st.dataframe(cv_df, use_container_width=True, hide_index=True)

    fig = px.bar(
        cv_df,
        x="Model",
        y="Mean ROC-AUC",
        error_y="Standard Deviation",
        text="Mean ROC-AUC"
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        height=350,
        plot_bgcolor="#111C2E",
        paper_bgcolor="#0B1120",
        font_color="#E5E7EB",
        yaxis=dict(range=[0, 1])
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Feature importance
    st.subheader("Feature Importance")

    importance_df = pd.DataFrame(
        list(feature_importance.items()),
        columns=["Feature", "Importance"]
    ).sort_values("Importance", ascending=False)

    fig = px.bar(
        importance_df.head(15).sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        text="Importance"
    )

    fig.update_layout(
        height=500,
        plot_bgcolor="#111C2E",
        paper_bgcolor="#0B1120",
        font_color="#E5E7EB"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Feature importance is a global model-level measure. "
        "It does not explain the cause of an individual prediction."
    )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    cm = np.array(artifact["confusion_matrix"])

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted Failed", "Predicted Successful"],
        y=["Actual Failed", "Actual Successful"],
        color_continuous_scale="Blues",
        aspect="auto"
    )

    fig.update_layout(
        height=400,
        paper_bgcolor="#0B1120",
        font_color="#E5E7EB"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Classification report
    st.subheader("Classification Report")

    report_df = pd.DataFrame(
        artifact["classification_report"]
    ).T

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )

    st.divider()

    # Dataset metadata
    st.subheader("Training Information")

    dataset_info = artifact["dataset_info"]

    for key, value in dataset_info.items():
        st.write(f"**{key.replace('_', ' ').title()}:** {value}")

    st.write(f"**Training date:** {artifact['training_date']}")
    st.write(f"**Scikit-learn version:** {artifact['sklearn_version']}")

    st.warning(
        "The dataset contains campaigns from 2012–2013. "
        "Model performance on a random test split does not establish "
        "reliability on modern Kickstarter campaigns. "
        "The displayed probabilities are not necessarily calibrated."
    )


# ============================================================
# 13. PREDICTION HISTORY
# ============================================================

st.divider()

st.subheader("🕘 Prediction History")

history = st.session_state.prediction_history

if history:

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Export Prediction History",
        record_to_csv(history),
        file_name="prediction_history.csv",
        mime="text/csv"
    )

else:
    st.caption("No predictions have been generated in this session.")


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "Kickstarter Campaign Intelligence | "
    "Python · Pandas · Scikit-learn · Streamlit · Plotly"
)

st.caption(
    "Predictions are estimates based on historical 2012–2013 campaign data."
)
