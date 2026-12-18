
import os
import json
import shutil
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide"
)

DATASET_PATH = "student_performance.csv"

MODEL_DIR = "models"
RESULT_DIR = "results"

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
INFO_PATH = os.path.join(MODEL_DIR, "model_info.json")

COMPARISON_PATH = os.path.join(
    RESULT_DIR, "model_comparison.csv"
)

GRAPH_PATH = os.path.join(
    RESULT_DIR, "model_comparison.png"
)

CM_PATH = os.path.join(
    RESULT_DIR, "confusion_matrix.png"
)

PREDICTIONS_PATH = os.path.join(
    RESULT_DIR, "test_predictions.csv"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

FEATURES = [
    "Previous_Scores",
    "Attendance",
    "Hours_Studied",
    "Tutoring_Sessions",
    "Sleep_Hours",
    "Motivation_Level"
]

NUMERIC_FEATURES = [
    "Previous_Scores",
    "Attendance",
    "Hours_Studied",
    "Tutoring_Sessions",
    "Sleep_Hours"
]

CATEGORICAL_FEATURES = [
    "Motivation_Level"
]

REQUIRED_COLUMNS = FEATURES + ["Exam_Score"]

CLASSES = ["Low", "Medium", "High"]


# =====================================================
# 2. PROFESSIONAL DARK BLUE DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg, #080F1F, #101D35, #142B4D
    );
    color: #F8FAFC;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stHeader"] {
    background: rgba(8, 15, 31, 0.95);
}

h1, h2, h3, h4, h5, p, label {
    color: #F8FAFC !important;
}

[data-testid="stMarkdownContainer"] {
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #0B1730, #102C50
    );
    border-right: 1px solid #2563EB;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.main-header {
    background: linear-gradient(
        120deg, #102344, #1557A5, #2563EB
    );
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #3B82F6;
    box-shadow: 0 8px 30px rgba(37,99,235,0.25);
    margin-bottom: 28px;
}

.main-header h1,
.main-header h2 {
    color: white !important;
    font-weight: 800;
}

.main-header p {
    color: #DBEAFE !important;
}

.stat-card {
    background: linear-gradient(
        145deg, #172C4D, #1D3B65
    );
    padding: 23px;
    border-radius: 16px;
    border: 1px solid #315783;
    margin-bottom: 12px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.2);
}

.stat-card h4 {
    color: #93C5FD !important;
    font-size: 13px;
    letter-spacing: 1px;
    margin: 0;
}

.stat-card h2 {
    color: #FFFFFF !important;
    font-size: 26px;
    margin-top: 10px;
    font-weight: 800;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    background: linear-gradient(
        90deg, #2563EB, #0EA5E9
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 18px;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #1D4ED8;
    border: 1px solid #60A5FA;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background-color: #172C4D !important;
    color: white !important;
    border: 1px solid #3B5D85 !important;
    border-radius: 8px;
}

[data-testid="stDataFrame"] {
    background: #172C4D;
    border: 1px solid #315783;
    border-radius: 12px;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #172C4D, #1D3B65
    );
    border: 1px solid #315783;
    padding: 16px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #93C5FD !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #315783;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. DATASET LOADING
# =====================================================

def load_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            "Dataset not found! Please add "
            "student_performance.csv to project folder."
        )

    df = pd.read_csv(DATASET_PATH)

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    return df


def display_dataset(df):

    result = df.copy()

    result.insert(
        0,
        "Record_ID",
        range(1, len(result) + 1)
    )

    return result


def backup_dataset():

    backup_path = DATASET_PATH + ".backup"

    if not os.path.exists(backup_path):
        shutil.copy2(DATASET_PATH, backup_path)


def dataset_summary(df):

    return len(df), len(df.columns)


# =====================================================
# 4. INVALIDATE OLD MODEL
# =====================================================

def invalidate_model():

    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)

    if os.path.exists(INFO_PATH):
        os.remove(INFO_PATH)

    # Clear old analytics from current session

    for key in [
        "results_df",
        "fig1",
        "fig2",
        "best_name",
        "best_f1",
        "usable_records"
    ]:
        st.session_state.pop(key, None)


# =====================================================
# 5. ADD STUDENT RECORD
# =====================================================

def add_record(
    previous_scores,
    attendance,
    hours_studied,
    tutoring_sessions,
    sleep_hours,
    motivation_level,
    exam_score
):

    df = load_dataset()

    if not 50 <= previous_scores <= 100:
        raise ValueError("Previous scores must be 50-100.")

    if not 60 <= attendance <= 100:
        raise ValueError("Attendance must be 60-100.")

    if not 1 <= hours_studied <= 44:
        raise ValueError("Study hours must be 1-44.")

    if not 0 <= tutoring_sessions <= 8:
        raise ValueError("Tutoring sessions must be 0-8.")

    if not 4 <= sleep_hours <= 10:
        raise ValueError("Sleep hours must be 4-10.")

    if not 0 <= exam_score <= 100:
        raise ValueError("Exam score must be 0-100.")

    if motivation_level not in CLASSES:
        raise ValueError("Select a valid motivation level.")

    new_record = {
        column: np.nan
        for column in df.columns
    }

    new_record.update({
        "Previous_Scores": previous_scores,
        "Attendance": attendance,
        "Hours_Studied": hours_studied,
        "Tutoring_Sessions": tutoring_sessions,
        "Sleep_Hours": sleep_hours,
        "Motivation_Level": motivation_level,
        "Exam_Score": exam_score
    })

    backup_dataset()

    new_df = pd.DataFrame([new_record])

    updated_df = pd.concat(
        [df, new_df],
        ignore_index=True
    )

    updated_df.to_csv(
        DATASET_PATH,
        index=False
    )

    invalidate_model()

    return updated_df


# =====================================================
# 6. REMOVE STUDENT RECORDS
# =====================================================

def remove_records(record_ids):

    df = load_dataset()

    if not record_ids.strip():
        raise ValueError("Enter Record IDs to remove.")

    try:
        ids = [
            int(value.strip())
            for value in record_ids.split(",")
        ]

    except ValueError:
        raise ValueError(
            "Enter valid IDs separated by commas."
        )

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate Record IDs are not allowed."
        )

    if any(
        record_id < 1 or record_id > len(df)
        for record_id in ids
    ):
        raise ValueError(
            "Invalid Record ID. Refresh the dataset."
        )

    if len(df) - len(ids) < 10:
        raise ValueError(
            "At least 10 records must remain."
        )

    backup_dataset()

    positions = [record_id - 1 for record_id in ids]

    updated_df = df.drop(
        df.index[positions]
    ).reset_index(drop=True)

    updated_df.to_csv(
        DATASET_PATH,
        index=False
    )

    invalidate_model()

    return updated_df


# =====================================================
# 7. CREATE PERFORMANCE CATEGORIES
# =====================================================

def create_category(score):

    if score < 60:
        return "Low"

    elif score < 80:
        return "Medium"

    else:
        return "High"


# =====================================================
# 8. PREPARE DATASET
# =====================================================

def prepare_data():

    df = load_dataset()

    df = df[REQUIRED_COLUMNS].copy()

    df["Motivation_Level"] = (
        df["Motivation_Level"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    df["Motivation_Level"] = df[
        "Motivation_Level"
    ].replace({
        "": pd.NA,
        "Nan": pd.NA,
        "None": pd.NA
    })

    for column in NUMERIC_FEATURES + ["Exam_Score"]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove invalid target records

    df = df.dropna(subset=["Exam_Score"])

    df = df[
        df["Exam_Score"].between(0, 100)
    ]

    df = df.drop_duplicates()

    if len(df) < 15:
        raise ValueError(
            "At least 15 valid records are required "
            "for model training."
        )

    # Create output classes

    df["Performance_Category"] = (
        df["Exam_Score"].apply(create_category)
    )

    X = df[FEATURES]
    y = df["Performance_Category"]

    if y.nunique() != 3:
        raise ValueError(
            "Dataset must contain Low, Medium "
            "and High performance categories."
        )

    if y.value_counts().min() < 5:
        raise ValueError(
            "Each category must have at least "
            "5 records."
        )

    return X, y


# =====================================================
# 9. PREPROCESSING PIPELINE
# =====================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OrdinalEncoder(
                categories=[["Low", "Medium", "High"]],
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    return preprocessor


# =====================================================
# 10. TRAIN AND EVALUATE MODELS
# =====================================================

def evaluate_models():

    X, y = prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    algorithms = {

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            random_state=42
        ),

        "Naive Bayes": GaussianNB(),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            random_state=42
        )
    }

    results = []

    best_f1 = -1
    best_model = None
    best_name = None

    for name, algorithm in algorithms.items():

        model = Pipeline([
            (
                "preprocessor",
                create_preprocessor()
            ),
            (
                "classifier",
                algorithm
            )
        ])

        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)

        test_predictions = model.predict(X_test)

        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        accuracy = accuracy_score(
            y_test,
            test_predictions
        )

        precision = precision_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0
        )

        results.append({

            "Algorithm": name,

            "Training Accuracy": round(
                train_accuracy, 4
            ),

            "Accuracy": round(
                accuracy, 4
            ),

            "Precision": round(
                precision, 4
            ),

            "Recall": round(
                recall, 4
            ),

            "F1-Score": round(
                f1, 4
            )
        })

        if f1 > best_f1:

            best_f1 = f1
            best_model = model
            best_name = name

    # Save best model

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    with open(INFO_PATH, "w") as file:

        json.dump({

            "best_model": best_name,

            "best_f1_score": float(best_f1),

            "features": FEATURES,

            "classes": CLASSES,

            "thresholds": {
                "Low": "Below 60",
                "Medium": "60 to below 80",
                "High": "80 to 100"
            }

        }, file, indent=4)

    results_df = pd.DataFrame(results)

    # Save comparison results

    results_df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    # Model comparison graph

    fig1, ax1 = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=results_df,
        x="Algorithm",
        y="F1-Score",
        color="#3B82F6",
        ax=ax1
    )

    ax1.set_title(
        "Machine Learning Model Comparison"
    )

    ax1.set_ylim(0, 1)

    ax1.set_ylabel("Macro F1-Score")

    ax1.set_xlabel("Algorithms")

    fig1.tight_layout()

    fig1.savefig(
        GRAPH_PATH,
        dpi=300
    )

    # Confusion matrix

    best_predictions = best_model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=CLASSES
    )

    fig2, ax2 = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        linewidths=1,
        ax=ax2
    )

    ax2.set_title(
        f"Confusion Matrix - {best_name}"
    )

    ax2.set_xlabel("Predicted Category")

    ax2.set_ylabel("Actual Category")

    fig2.tight_layout()

    fig2.savefig(
        CM_PATH,
        dpi=300
    )

    # Save test predictions

    test_results = X_test.copy()

    test_results["Actual_Category"] = y_test

    test_results["Predicted_Category"] = (
        best_predictions
    )

    test_results.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    return (
        results_df,
        fig1,
        fig2,
        best_name,
        best_f1,
        len(X)
    )


# =====================================================
# 11. STUDENT PERFORMANCE PREDICTION
# =====================================================

def predict_performance(
    previous_scores,
    attendance,
    hours_studied,
    tutoring_sessions,
    sleep_hours,
    motivation_level
):

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Please train models first from Model Analytics."
        )

    if not 50 <= previous_scores <= 100:
        raise ValueError(
            "Previous scores must be 50-100."
        )

    if not 60 <= attendance <= 100:
        raise ValueError(
            "Attendance must be 60-100."
        )

    if not 1 <= hours_studied <= 44:
        raise ValueError(
            "Study hours must be 1-44."
        )

    if not 0 <= tutoring_sessions <= 8:
        raise ValueError(
            "Tutoring sessions must be 0-8."
        )

    if not 4 <= sleep_hours <= 10:
        raise ValueError(
            "Sleep hours must be 4-10."
        )

    if motivation_level not in CLASSES:
        raise ValueError(
            "Select a valid motivation level."
        )

    model = joblib.load(MODEL_PATH)

    student = pd.DataFrame([{

        "Previous_Scores": previous_scores,

        "Attendance": attendance,

        "Hours_Studied": hours_studied,

        "Tutoring_Sessions": tutoring_sessions,

        "Sleep_Hours": sleep_hours,

        "Motivation_Level": motivation_level

    }])

    prediction = model.predict(student)[0]

    probabilities = model.predict_proba(student)[0]

    probability_result = {

        category: float(probability)

        for category, probability in zip(
            model.classes_,
            probabilities
        )

    }

    confidence = (
        probability_result[prediction] * 100
    )

    return prediction, probability_result, confidence


# =====================================================
# 12. MAIN HEADER
# =====================================================

st.markdown("""
<div class="main-header">

    <h1>🎓 EduPredict AI</h1>

    <h2>Student Performance Dashboard</h2>

    <p>
        Intelligent Academic Analytics Powered by Machine Learning
    </p>

    <b>● Dashboard Active</b>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 13. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🎓 EduPredict AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Prediction",
        "Dataset Management",
        "Model Analytics",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Intelligent Student Performance Prediction System"
)


# =====================================================
# 14. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("Dashboard Overview")

    try:

        df = load_dataset()

        total_records = len(df)

        total_columns = len(df.columns)

    except Exception as e:

        total_records = 0

        total_columns = 0

        st.error(str(e))

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.markdown(
            f"""
            <div class="stat-card">
                <h4>TOTAL RECORDS</h4>
                <h2>{total_records:,}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="stat-card">
                <h4>ML ALGORITHMS</h4>
                <h2>03 Models</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            """
            <div class="stat-card">
                <h4>INPUT FEATURES</h4>
                <h2>06 Features</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:

        st.markdown(
            """
            <div class="stat-card">
                <h4>OUTPUT CLASSES</h4>
                <h2>03 Classes</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.subheader("Project Information")

    st.write(
        "This system predicts student academic performance "
        "using three supervised machine learning algorithms."
    )

    st.info(
        "Navigate using the sidebar to predict performance, "
        "manage the dataset and evaluate machine learning models."
    )

    st.subheader("System Features")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:

        st.markdown("### 📊 Dashboard")

        st.write(
            "View dataset statistics and project information."
        )

    with feature2:

        st.markdown("### 🎯 Prediction")

        st.write(
            "Predict student performance using machine learning."
        )

    with feature3:

        st.markdown("### 📈 Analytics")

        st.write(
            "Compare algorithms and visualize evaluation results."
        )


# =====================================================
# 15. PREDICTION PAGE
# =====================================================

elif page == "Prediction":

    st.title("Student Performance Prediction")

    st.write(
        "Enter student information to predict academic performance."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            previous_scores = st.slider(
                "Previous Scores",
                50, 100, 72
            )

            attendance = st.slider(
                "Attendance Percentage",
                60, 100, 85
            )

            hours_studied = st.slider(
                "Weekly Study Hours",
                1, 44, 20
            )

        with col2:

            tutoring_sessions = st.slider(
                "Tutoring Sessions",
                0, 8, 2
            )

            sleep_hours = st.slider(
                "Sleep Hours",
                4, 10, 7
            )

            motivation_level = st.selectbox(
                "Motivation Level",
                CLASSES,
                index=1
            )

        predict_btn = st.form_submit_button(
            "Predict Performance",
            type="primary",
            use_container_width=True
        )

    if predict_btn:

        try:

            (
                prediction,
                probabilities,
                confidence
            ) = predict_performance(
                previous_scores,
                attendance,
                hours_studied,
                tutoring_sessions,
                sleep_hours,
                motivation_level
            )

            st.markdown("---")

            st.subheader("Prediction Results")

            if prediction == "High":

                st.success(
                    f"Predicted Category: {prediction}"
                )

            elif prediction == "Medium":

                st.warning(
                    f"Predicted Category: {prediction}"
                )

            else:

                st.error(
                    f"Predicted Category: {prediction}"
                )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

            with col2:

                st.metric(
                    "Predicted Category",
                    prediction
                )

            st.subheader("Class Probabilities")

            probability_df = pd.DataFrame({

                "Category": list(probabilities.keys()),

                "Probability": list(
                    probabilities.values()
                )

            })

            st.bar_chart(
                probability_df.set_index("Category")
            )

            st.subheader("Student Information")

            st.dataframe(
                pd.DataFrame([{

                    "Previous Scores": previous_scores,

                    "Attendance": attendance,

                    "Study Hours": hours_studied,

                    "Tutoring Sessions": tutoring_sessions,

                    "Sleep Hours": sleep_hours,

                    "Motivation": motivation_level

                }]),
                use_container_width=True
            )

            st.info(
                "This prediction is an estimate based on the "
                "available dataset. It should support teacher "
                "judgement, not replace it."
            )

        except Exception as e:

            st.error(str(e))


# =====================================================
# 16. DATASET MANAGEMENT PAGE
# =====================================================

elif page == "Dataset Management":

    st.title("Student Dataset Management")

    try:

        df = load_dataset()

        records, columns = dataset_summary(df)

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Records",
            records
        )

        col2.metric(
            "Total Columns",
            columns
        )

        st.subheader("Student Dataset")

        st.dataframe(
            display_dataset(df),
            use_container_width=True,
            height=400
        )

        st.download_button(
            "Download Dataset CSV",

            data=df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="student_performance.csv",

            mime="text/csv"
        )

    except Exception as e:

        st.error(str(e))

        st.stop()

    st.markdown("---")

    st.subheader("Add New Student Record")

    with st.form("add_record_form"):

        col1, col2 = st.columns(2)

        with col1:

            add_previous = st.slider(
                "Previous Scores",
                50, 100, 75,
                key="add_previous"
            )

            add_attendance = st.slider(
                "Attendance",
                60, 100, 85,
                key="add_attendance"
            )

            add_hours = st.slider(
                "Weekly Study Hours",
                1, 44, 20,
                key="add_hours"
            )

        with col2:

            add_tutoring = st.slider(
                "Tutoring Sessions",
                0, 8, 2,
                key="add_tutoring"
            )

            add_sleep = st.slider(
                "Sleep Hours",
                4, 10, 7,
                key="add_sleep"
            )

            add_motivation = st.selectbox(
                "Motivation Level",
                CLASSES,
                index=1,
                key="add_motivation"
            )

        add_exam_score = st.slider(
            "Exam Score",
            0, 100, 75,
            key="add_exam_score"
        )

        add_btn = st.form_submit_button(
            "Add Student Record",
            type="primary"
        )

    if add_btn:

        try:

            updated_df = add_record(
                add_previous,
                add_attendance,
                add_hours,
                add_tutoring,
                add_sleep,
                add_motivation,
                add_exam_score
            )

            st.success(
                "Student record added successfully!"
            )

            st.metric(
                "Updated Total Records",
                len(updated_df)
            )

            st.info(
                "The previous trained model has been invalidated. "
                "Please train the models again."
            )

        except Exception as e:

            st.error(str(e))

    st.markdown("---")

    st.subheader("Remove Student Records")

    st.write(
        "Enter Record IDs separated by commas. "
        "Example: 2, 5, 8"
    )

    with st.form("remove_record_form"):

        record_ids = st.text_input(
            "Record IDs",
            placeholder="2, 5, 8"
        )

        remove_btn = st.form_submit_button(
            "Remove Selected Records",
            type="primary"
        )

    if remove_btn:

        try:

            updated_df = remove_records(record_ids)

            st.success(
                f"Successfully removed records. "
                f"Remaining records: {len(updated_df)}"
            )

            st.info(
                "The previous trained model has been invalidated. "
                "Train models again before making predictions."
            )

            st.dataframe(
                display_dataset(updated_df),
                use_container_width=True
            )

        except Exception as e:

            st.error(str(e))


# =====================================================
# 17. MODEL ANALYTICS PAGE
# =====================================================

elif page == "Model Analytics":

    st.title("Machine Learning Model Analytics")

    st.write("""
    Train and compare three classification algorithms:

    - Decision Tree
    - Gaussian Naive Bayes
    - Support Vector Machine
    """)

    st.markdown("---")

    if st.button(
        "Train Models & Generate Results",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Training models. Please wait..."
            ):

                (
                    results_df,
                    fig1,
                    fig2,
                    best_name,
                    best_f1,
                    usable_records
                ) = evaluate_models()

                st.session_state["results_df"] = results_df

                st.session_state["fig1"] = fig1

                st.session_state["fig2"] = fig2

                st.session_state["best_name"] = best_name

                st.session_state["best_f1"] = best_f1

                st.session_state["usable_records"] = (
                    usable_records
                )

            st.success(
                "Training completed successfully!"
            )

        except Exception as e:

            st.error(
                f"Training failed: {str(e)}"
            )

    if "results_df" in st.session_state:

        st.markdown("---")

        st.subheader("Best Model Selection")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Selected Model",
            st.session_state["best_name"]
        )

        col2.metric(
            "Best Macro F1-Score",
            f"{st.session_state['best_f1']:.4f}"
        )

        col3.metric(
            "Usable Records",
            st.session_state["usable_records"]
        )

        st.markdown("---")

        st.subheader("Model Comparison Table")

        st.dataframe(
            st.session_state["results_df"],
            use_container_width=True
        )

        st.subheader("Model Comparison Graph")

        st.pyplot(
            st.session_state["fig1"],
            use_container_width=True
        )

        st.subheader("Confusion Matrix")

        st.pyplot(
            st.session_state["fig2"],
            use_container_width=True
        )

        st.download_button(
            "Download Model Comparison CSV",

            data=st.session_state["results_df"].to_csv(
                index=False
            ).encode("utf-8"),

            file_name="model_comparison.csv",

            mime="text/csv"
        )

        # Download test predictions

        if os.path.exists(PREDICTIONS_PATH):

            with open(
                PREDICTIONS_PATH, "rb"
            ) as file:

                st.download_button(
                    "Download Test Predictions CSV",

                    data=file,

                    file_name="test_predictions.csv",

                    mime="text/csv"
                )

    else:

        st.info(
            "Click Train Models to generate evaluation results."
        )


# =====================================================
# 18. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.title("About EduPredict AI")

    st.markdown("""
    ### Project Objective

    To predict student academic performance using
    supervised machine learning algorithms.

    ### Six Input Features

    1. Previous Scores
    2. Attendance
    3. Weekly Study Hours
    4. Tutoring Sessions
    5. Sleep Hours
    6. Motivation Level

    ### Machine Learning Algorithms

    - Decision Tree
    - Gaussian Naive Bayes
    - Support Vector Machine

    ### Output Categories

    - Low
    - Medium
    - High

    ### Performance Classification

    - Low: Exam score below 60
    - Medium: Exam score from 60 to below 80
    - High: Exam score from 80 to 100

    ### Evaluation Metrics

    - Accuracy
    - Precision
    - Recall
    - Macro F1-Score
    - Confusion Matrix

    ### Technologies Used

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Joblib

    ### Important Notice

    Predictions are estimates based on the available dataset.
    They should support teacher judgement, not replace it.
    """)


# =====================================================
# 19. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <center>
        <b>EduPredict AI</b><br>
        Intelligent Student Performance Prediction System<br>
        Machine Learning Project
    </center>
    """,
    unsafe_allow_html=True
)
