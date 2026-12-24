
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn

from datetime import datetime, timezone

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "KickStarter Small Data 2012 13 (1).xlsx"
SHEET_NAME = "Sheet1"
MODEL_PATH = "model.joblib"

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "duration_days",
    "log_goal",
    "launch_month",
    "launch_dow",
    "title_len",
    "title_words"
]

CATEGORICAL_FEATURES = ["Category", "Country"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading Kickstarter dataset...")

df = pd.read_excel(
    DATASET_PATH,
    sheet_name=SHEET_NAME,
    engine="openpyxl"
)

print("Original dataset:", df.shape)

required_columns = [
    "ID", "Name", "Category", "Country",
    "Launched", "Deadline", "Goal",
    "Pledged", "Backers", "State"
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

# ============================================================
# FILTER TARGET CLASSES
# ============================================================

df = df[df["State"].isin(["Successful", "Failed"])].copy()

df["target"] = (df["State"] == "Successful").astype(int)

print("After filtering:", df.shape)

# ============================================================
# CLEAN DATA
# ============================================================

df["Launched"] = pd.to_datetime(df["Launched"], errors="coerce")
df["Deadline"] = pd.to_datetime(df["Deadline"], errors="coerce")
df["Goal"] = pd.to_numeric(df["Goal"], errors="coerce")

df.dropna(
    subset=["Launched", "Deadline", "Goal", "Category", "Country"],
    inplace=True
)

df["Category"] = df["Category"].astype(str).str.strip()
df["Country"] = df["Country"].astype(str).str.strip()

df = df[
    (df["Category"] != "") &
    (df["Country"] != "") &
    (df["Goal"] > 0)
].copy()

# ============================================================
# FEATURE ENGINEERING
# ============================================================

df["duration_days"] = (
    df["Deadline"] - df["Launched"]
).dt.days

df = df[df["duration_days"] > 0].copy()

df["log_goal"] = np.log1p(df["Goal"])
df["launch_month"] = df["Launched"].dt.month
df["launch_dow"] = df["Launched"].dt.dayofweek

df["title_len"] = (
    df["Name"].fillna("").astype(str).str.len()
)

df["title_words"] = (
    df["Name"].fillna("").astype(str).str.split().str.len()
)

X = df[FEATURE_COLUMNS].copy()
y = df["target"].copy()

X["Category"] = X["Category"].astype(str)
X["Country"] = X["Country"].astype(str)

categories = sorted(X["Category"].unique().tolist())
countries = sorted(X["Country"].unique().tolist())

print("\nCleaned dataset:", df.shape)
print("Categories:", len(categories))
print("Countries:", len(countries))
print("\nTarget distribution:\n", y.value_counts())

# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        )
    ]
)

# ============================================================
# MODEL CANDIDATES
# ============================================================

candidates = {
    "Random Forest": RandomForestClassifier(
        n_estimators=250,
        max_depth=18,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

# ============================================================
# CROSS-VALIDATION MODEL SELECTION
# ============================================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_results = {}
pipelines = {}

print("\nComparing models using 3-fold cross-validation...")

for name, classifier in candidates.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_results[name] = {
        "mean_roc_auc": float(scores.mean()),
        "std_roc_auc": float(scores.std()),
        "fold_scores": scores.tolist()
    }

    pipelines[name] = pipeline

    print(
        f"{name}: "
        f"{scores.mean():.4f} "
        f"+/- {scores.std():.4f}"
    )

best_model_name = max(
    cv_results,
    key=lambda name: cv_results[name]["mean_roc_auc"]
)

model = pipelines[best_model_name]

print(f"\nSelected model: {best_model_name}")

# ============================================================
# FINAL TRAINING
# ============================================================

print("\nTraining selected model...")

model.fit(X_train, y_train)

# ============================================================
# TEST EVALUATION
# ============================================================

y_pred = model.predict(X_test)

class_index = list(model.classes_).index(1)

y_probability = model.predict_proba(X_test)[:, class_index]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probability)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Failed", "Successful"],
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\n" + "=" * 55)
print("MODEL PERFORMANCE")
print("=" * 55)

print("Selected model:", best_model_name)
print(f"Accuracy : {accuracy:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Failed", "Successful"],
        zero_division=0
    )
)

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

classifier = model.named_steps["classifier"]

feature_names = (
    model.named_steps["preprocessor"].get_feature_names_out()
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": classifier.feature_importances_
}).sort_values("importance", ascending=False)

feature_importance = {
    str(row.feature): float(row.importance)
    for row in importance_df.itertuples()
}

# ============================================================
# CATEGORY SUCCESS RATES
# ============================================================

category_success_rates = (
    df.groupby("Category")["target"]
    .mean()
    .mul(100)
    .round(2)
    .to_dict()
)

# ============================================================
# SAVE ARTIFACT
# ============================================================

artifact = {
    "model": model,
    "model_name": best_model_name,

    "categories": categories,
    "countries": countries,

    "feature_columns": FEATURE_COLUMNS,

    "metrics": {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "cv_roc_auc": cv_results[best_model_name]["mean_roc_auc"],
        "cv_roc_auc_std": cv_results[best_model_name]["std_roc_auc"]
    },

    "cv_results": cv_results,
    "classification_report": report,
    "confusion_matrix": cm.tolist(),

    "feature_importance": feature_importance,

    "category_success_rates": category_success_rates,

    "dataset_info": {
        "original_records": 85997,
        "cleaned_records": int(len(df)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "categories": len(categories),
        "countries": len(countries),
        "year_range": "2012-2013"
    },

    "training_date": datetime.now(timezone.utc).isoformat(),
    "sklearn_version": sklearn.__version__
}

joblib.dump(artifact, MODEL_PATH)

print("\nModel saved:", MODEL_PATH)
print("Training completed successfully.")
