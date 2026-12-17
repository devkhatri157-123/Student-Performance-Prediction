
import os
import json
import shutil
import joblib
import gradio as gr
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

DATASET_PATH = "student_performance.csv"

MODEL_DIR = "models"
RESULT_DIR = "results"

MODEL_PATH = os.path.join(
    MODEL_DIR, "best_model.pkl"
)

INFO_PATH = os.path.join(
    MODEL_DIR, "model_info.json"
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
# 2. DATASET LOADING
# =====================================================

def load_dataset():

    if not os.path.exists(DATASET_PATH):

        raise gr.Error(
            "Dataset not found! Add student_performance.csv "
            "to your project folder."
        )

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:

        raise gr.Error(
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


def dataset_summary(df):

    return (
        f"{len(df):,}",
        f"{len(df.columns)}"
    )


# =====================================================
# 3. DATASET VIEW
# =====================================================

def view_dataset():

    df = load_dataset()

    records, columns = dataset_summary(df)

    return (
        display_dataset(df),
        records,
        columns,
        "Dataset loaded successfully."
    )


# =====================================================
# 4. BACKUP DATASET
# =====================================================

def backup_dataset():

    backup_path = DATASET_PATH + ".backup"

    if not os.path.exists(backup_path):

        shutil.copy2(
            DATASET_PATH,
            backup_path
        )


# =====================================================
# 5. ADD NEW STUDENT RECORD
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

    values = [
        previous_scores,
        attendance,
        hours_studied,
        tutoring_sessions,
        sleep_hours,
        exam_score
    ]

    if any(value is None for value in values):
        raise gr.Error("Please complete all student fields.")

    if not 50 <= previous_scores <= 100:
        raise gr.Error("Previous scores must be 50-100.")

    if not 60 <= attendance <= 100:
        raise gr.Error("Attendance must be 60-100.")

    if not 1 <= hours_studied <= 44:
        raise gr.Error("Study hours must be 1-44.")

    if not 0 <= tutoring_sessions <= 8:
        raise gr.Error("Tutoring sessions must be 0-8.")

    if not 4 <= sleep_hours <= 10:
        raise gr.Error("Sleep hours must be 4-10.")

    if not 0 <= exam_score <= 100:
        raise gr.Error("Exam score must be 0-100.")

    if motivation_level not in ["Low", "Medium", "High"]:
        raise gr.Error("Select a valid motivation level.")

    # Preserve other original CSV columns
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

    new_df = pd.DataFrame(
        [new_record],
        columns=df.columns
    )

    updated_df = pd.concat(
        [df, new_df],
        ignore_index=True
    )

    updated_df.to_csv(
        DATASET_PATH,
        index=False
    )

    records, columns = dataset_summary(updated_df)

    return (
        display_dataset(updated_df),
        records,
        columns,
        "New student record added successfully!"
    )


# =====================================================
# 6. REMOVE STUDENT RECORDS
# =====================================================

def remove_records(record_ids):

    df = load_dataset()

    if not record_ids or not record_ids.strip():

        raise gr.Error(
            "Enter Record IDs to remove."
        )

    try:

        ids = [
            int(value.strip())
            for value in record_ids.split(",")
        ]

    except ValueError:

        raise gr.Error(
            "Enter valid IDs separated by commas."
        )

    if len(ids) != len(set(ids)):

        raise gr.Error(
            "Duplicate Record IDs are not allowed."
        )

    if any(
        record_id < 1 or record_id > len(df)
        for record_id in ids
    ):

        raise gr.Error(
            "Invalid Record ID. Refresh the dataset and try again."
        )

    if len(df) - len(ids) < 10:

        raise gr.Error(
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

    records, columns = dataset_summary(updated_df)

    return (
        display_dataset(updated_df),
        records,
        columns,
        f"Successfully removed {len(ids)} record(s)."
    )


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

    df = df.dropna(
        subset=["Exam_Score"]
    )

    df = df[
        df["Exam_Score"].between(0, 100)
    ]

    df = df.drop_duplicates()

    # Create target labels

    df["Performance_Category"] = (
        df["Exam_Score"].apply(create_category)
    )

    X = df[FEATURES]

    y = df["Performance_Category"]

    if y.nunique() != 3:

        raise gr.Error(
            "Dataset must contain Low, Medium and High classes."
        )

    if y.value_counts().min() < 5:

        raise gr.Error(
            "Each performance category needs at least "
            "5 records for reliable stratified splitting."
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
# 10. MODEL TRAINING AND EVALUATION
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

    trained_models = {}

    best_f1 = -1

    best_model = None

    best_name = None

    # Train all models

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

        model.fit(
            X_train,
            y_train
        )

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

        trained_models[name] = model

        # Select best model using Macro F1

        if f1 > best_f1:

            best_f1 = f1

            best_model = model

            best_name = name

    # =================================================
    # 11. SAVE BEST MODEL
    # =================================================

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

    # Save model comparison

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "model_comparison.csv"
        ),
        index=False
    )

    # =================================================
    # 12. MODEL COMPARISON GRAPH
    # =================================================

    fig1, ax1 = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=results_df,
        x="Algorithm",
        y="F1-Score",
        hue="Algorithm",
        legend=False,
        palette="Blues_d",
        ax=ax1
    )

    ax1.set_title(
        "Machine Learning Model Comparison",
        fontsize=15,
        fontweight="bold"
    )

    ax1.set_ylim(0, 1)

    ax1.set_ylabel("Macro F1-Score")

    ax1.set_xlabel("Algorithms")

    fig1.tight_layout()

    fig1.savefig(
        os.path.join(
            RESULT_DIR,
            "model_comparison.png"
        ),
        dpi=300
    )

    # =================================================
    # 13. CONFUSION MATRIX
    # =================================================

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
        f"Confusion Matrix - {best_name}",
        fontsize=14,
        fontweight="bold"
    )

    ax2.set_xlabel("Predicted Category")

    ax2.set_ylabel("Actual Category")

    fig2.tight_layout()

    fig2.savefig(
        os.path.join(
            RESULT_DIR,
            "confusion_matrix.png"
        ),
        dpi=300
    )

    # Save test predictions for analysis

    test_results = X_test.copy()

    test_results["Actual_Category"] = y_test

    test_results["Predicted_Category"] = best_predictions

    test_results.to_csv(
        os.path.join(
            RESULT_DIR,
            "test_predictions.csv"
        ),
        index=False
    )

    status = (
        f"Training completed successfully! "
        f"{len(X)} usable records were evaluated."
    )

    best_text = f"Selected Model: {best_name}"

    f1_text = f"Best Macro F1-Score: {best_f1:.4f}"

    return (
        results_df,
        fig1,
        fig2,
        best_text,
        f1_text,
        status
    )


# =====================================================
# 14. LIVE STUDENT PREDICTION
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

        raise gr.Error(
            "Please train models first from Model Analytics."
        )

    values = [
        previous_scores,
        attendance,
        hours_studied,
        tutoring_sessions,
        sleep_hours
    ]

    if any(value is None for value in values):

        raise gr.Error(
            "Complete all student information."
        )

    if not 50 <= previous_scores <= 100:
        raise gr.Error("Previous scores must be 50-100.")

    if not 60 <= attendance <= 100:
        raise gr.Error("Attendance must be 60-100.")

    if not 1 <= hours_studied <= 44:
        raise gr.Error("Study hours must be 1-44.")

    if not 0 <= tutoring_sessions <= 8:
        raise gr.Error("Tutoring sessions must be 0-8.")

    if not 4 <= sleep_hours <= 10:
        raise gr.Error("Sleep hours must be 4-10.")

    if motivation_level not in CLASSES:

        raise gr.Error(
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

    confidence = probability_result[prediction] * 100

    explanation = f"""
## Student Prediction Analysis

### Predicted Category: {prediction}

| Student Feature | Value |
|---|---:|
| Previous Scores | {previous_scores} |
| Attendance | {attendance}% |
| Weekly Study Hours | {hours_studied} |
| Tutoring Sessions | {tutoring_sessions} |
| Sleep Hours | {sleep_hours} |
| Motivation | {motivation_level} |

### Model Confidence

**{confidence:.2f}%**

This is the model's estimated probability for the
predicted category, not a guarantee of correctness.

The prediction is intended to support academic guidance
and should not replace teacher judgement.
"""

    return (
        probability_result,
        explanation
    )


# =====================================================
# 15. ADVANCED FRONTEND DESIGN
# =====================================================

CSS = """

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

.gradio-container {

    max-width: 1450px !important;

    margin: auto !important;

    font-family: 'Inter', sans-serif !important;

    background: #F1F5F9 !important;

}

#main-header {

    background: linear-gradient(
        120deg,
        #101D35,
        #174B85,
        #2563EB
    );

    padding: 30px;

    border-radius: 18px;

    color: white;

    margin-bottom: 22px;

}

#main-header h1 {

    color: white !important;

    font-size: 29px !important;

    font-weight: 800 !important;

}

#main-header p {

    color: #DBEAFE !important;

}

.stat-card {

    background: white;

    border: 1px solid #E2E8F0;

    border-radius: 14px;

    padding: 18px;

    min-height: 100px;

}

.stat-card h3 {

    color: #64748B;

    font-size: 12px;

}

.stat-card h2 {

    color: #172554;

    font-size: 24px;

    font-weight: 800;

}

button {

    border-radius: 9px !important;

}

#footer-note {

    text-align: center;

    color: #64748B;

    font-size: 12px;

    padding: 25px;

}

footer {

    display: none !important;

}

"""


# =====================================================
# 16. BUILD GRADIO APPLICATION
# =====================================================

with gr.Blocks(

    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="indigo",
        neutral_hue="slate"
    ),

    css=CSS,

    title="EduPredict AI - Student Analytics"

) as demo:

    # ================================================
    # HEADER
    # ================================================

    gr.HTML("""

    <div id="main-header">

        <div style="
            display:flex;
            justify-content:space-between;
            align-items:center;
            flex-wrap:wrap;
            gap:15px;
        ">

            <div>

                <div style="
                    font-size:13px;
                    letter-spacing:2px;
                    font-weight:700;
                    color:#BFDBFE;
                ">
                    EDUPREDICT AI
                </div>

                <h1>
                    Student Performance Dashboard
                </h1>

                <p>
                    Intelligent Academic Analytics
                    Powered by Machine Learning
                </p>

            </div>

            <div style="
                background:rgba(255,255,255,0.15);
                padding:14px;
                border-radius:10px;
            ">

                <div style="font-size:12px;">
                    SYSTEM STATUS
                </div>

                <b>● Dashboard Active</b>

            </div>

        </div>

    </div>

    """)

    # ================================================
    # DASHBOARD OVERVIEW
    # ================================================

    gr.Markdown("## Dashboard Overview")

    with gr.Row():

        gr.HTML("""
        <div class="stat-card">
            <h3>PROJECT TYPE</h3>
            <h2>Supervised ML</h2>
        </div>
        """)

        gr.HTML("""
        <div class="stat-card">
            <h3>ML ALGORITHMS</h3>
            <h2>03 Models</h2>
        </div>
        """)

        gr.HTML("""
        <div class="stat-card">
            <h3>INPUT FEATURES</h3>
            <h2>06 Features</h2>
        </div>
        """)

        gr.HTML("""
        <div class="stat-card">
            <h3>OUTPUT CLASSES</h3>
            <h2>03 Classes</h2>
        </div>
        """)

    gr.Markdown("---")

    # ================================================
    # MAIN TABS
    # ================================================

    with gr.Tabs():

        # ============================================
        # TAB 1: PREDICTION
        # ============================================

        with gr.Tab("Prediction"):

            gr.Markdown("## Student Performance Prediction")

            gr.Markdown(
                "Enter student information to predict academic performance."
            )

            with gr.Row():

                with gr.Column():

                    with gr.Group():

                        gr.Markdown("### Student Information")

                        previous_scores = gr.Slider(
                            50,
                            100,
                            value=72,
                            step=1,
                            label="Previous Scores"
                        )

                        attendance = gr.Slider(
                            60,
                            100,
                            value=85,
                            step=1,
                            label="Attendance Percentage"
                        )

                        hours_studied = gr.Slider(
                            1,
                            44,
                            value=20,
                            step=1,
                            label="Weekly Study Hours"
                        )

                        tutoring_sessions = gr.Slider(
                            0,
                            8,
                            value=2,
                            step=1,
                            label="Tutoring Sessions"
                        )

                        sleep_hours = gr.Slider(
                            4,
                            10,
                            value=7,
                            step=1,
                            label="Sleep Hours"
                        )

                        motivation_level = gr.Dropdown(
                            CLASSES,
                            value="Medium",
                            label="Motivation Level"
                        )

                        predict_btn = gr.Button(
                            "Predict Performance",
                            variant="primary"
                        )

                        clear_btn = gr.Button(
                            "Clear Form"
                        )

                with gr.Column():

                    with gr.Group():

                        gr.Markdown("### Prediction Results")

                        prediction_output = gr.Label(
                            label="Performance Category",
                            num_top_classes=3
                        )

                        explanation_output = gr.Markdown(
                            "Your prediction will appear here."
                        )

            predict_btn.click(

                fn=predict_performance,

                inputs=[
                    previous_scores,
                    attendance,
                    hours_studied,
                    tutoring_sessions,
                    sleep_hours,
                    motivation_level
                ],

                outputs=[
                    prediction_output,
                    explanation_output
                ]

            )

            clear_btn.click(

                fn=lambda: (
                    72, 85, 20, 2, 7, "Medium",
                    None,
                    "Your prediction will appear here."
                ),

                inputs=[],

                outputs=[
                    previous_scores,
                    attendance,
                    hours_studied,
                    tutoring_sessions,
                    sleep_hours,
                    motivation_level,
                    prediction_output,
                    explanation_output
                ]

            )

        # ============================================
        # TAB 2: DATASET MANAGEMENT
        # ============================================

        with gr.Tab("Dataset Management"):

            gr.Markdown("## Student Dataset Management")

            gr.Markdown(
                "Add, view and remove student records."
            )

            with gr.Row():

                with gr.Column():

                    total_records = gr.Textbox(
                        label="Total Records",
                        interactive=False
                    )

                with gr.Column():

                    total_columns = gr.Textbox(
                        label="Total Columns",
                        interactive=False
                    )

            view_btn = gr.Button(
                "View / Refresh Dataset",
                variant="primary"
            )

            dataset_table = gr.Dataframe(
                label="Student Dataset",
                interactive=False,
                max_height=400
            )

            dataset_status = gr.Textbox(
                label="Dataset Status",
                interactive=False
            )

            view_btn.click(

                fn=view_dataset,

                inputs=[],

                outputs=[
                    dataset_table,
                    total_records,
                    total_columns,
                    dataset_status
                ]

            )

            gr.Markdown("---")

            # ADD RECORD

            gr.Markdown("## Add New Student Record")

            with gr.Group():

                with gr.Row():

                    add_previous = gr.Slider(
                        50, 100,
                        value=75,
                        step=1,
                        label="Previous Scores"
                    )

                    add_attendance = gr.Slider(
                        60, 100,
                        value=85,
                        step=1,
                        label="Attendance"
                    )

                with gr.Row():

                    add_hours = gr.Slider(
                        1, 44,
                        value=20,
                        step=1,
                        label="Weekly Study Hours"
                    )

                    add_tutoring = gr.Slider(
                        0, 8,
                        value=2,
                        step=1,
                        label="Tutoring Sessions"
                    )

                with gr.Row():

                    add_sleep = gr.Slider(
                        4, 10,
                        value=7,
                        step=1,
                        label="Sleep Hours"
                    )

                    add_motivation = gr.Dropdown(
                        CLASSES,
                        value="Medium",
                        label="Motivation Level"
                    )

                add_exam_score = gr.Slider(
                    0, 100,
                    value=75,
                    step=1,
                    label="Exam Score"
                )

                add_btn = gr.Button(
                    "Add Student Record",
                    variant="primary"
                )

            add_btn.click(

                fn=add_record,

                inputs=[
                    add_previous,
                    add_attendance,
                    add_hours,
                    add_tutoring,
                    add_sleep,
                    add_motivation,
                    add_exam_score
                ],

                outputs=[
                    dataset_table,
                    total_records,
                    total_columns,
                    dataset_status
                ]

            )

            gr.Markdown("---")

            # REMOVE RECORD

            gr.Markdown("## Remove Student Records")

            gr.Markdown(
                "Enter Record IDs separated by commas. Example: 2, 5, 8"
            )

            remove_ids = gr.Textbox(
                label="Record IDs",
                placeholder="2, 5, 8"
            )

            remove_btn = gr.Button(
                "Remove Selected Records",
                variant="stop"
            )

            remove_btn.click(

                fn=remove_records,

                inputs=[remove_ids],

                outputs=[
                    dataset_table,
                    total_records,
                    total_columns,
                    dataset_status
                ]

            )

        # ============================================
        # TAB 3: MODEL ANALYTICS
        # ============================================

        with gr.Tab("Model Analytics"):

            gr.Markdown("## Machine Learning Model Analytics")

            gr.Markdown("""
            Train and compare all three classification algorithms.

            - Decision Tree
            - Gaussian Naive Bayes
            - Support Vector Machine
            """)

            with gr.Group():

                gr.Markdown("### Training Center")

                evaluate_btn = gr.Button(
                    "Train Models & Generate Results",
                    variant="primary"
                )

                evaluation_status = gr.Textbox(
                    label="Training Status",
                    interactive=False
                )

            gr.Markdown("---")

            gr.Markdown("### Best Model Selection")

            with gr.Row():

                best_model_output = gr.Textbox(
                    label="Selected Best Model",
                    interactive=False
                )

                best_f1_output = gr.Textbox(
                    label="Best Macro F1-Score",
                    interactive=False
                )

            gr.Markdown("### Model Comparison Table")

            results_table = gr.Dataframe(
                label="Evaluation Metrics",
                interactive=False
            )

            gr.Markdown("### Model Comparison Graph")

            comparison_plot = gr.Plot(
                label="F1-Score Comparison"
            )

            gr.Markdown("### Confusion Matrix")

            confusion_plot = gr.Plot(
                label="Best Model Confusion Matrix"
            )

            evaluate_btn.click(

                fn=evaluate_models,

                inputs=[],

                outputs=[
                    results_table,
                    comparison_plot,
                    confusion_plot,
                    best_model_output,
                    best_f1_output,
                    evaluation_status
                ],

                show_progress="full"

            )

        # ============================================
        # TAB 4: ABOUT PROJECT
        # ============================================

        with gr.Tab("About Project"):

            gr.Markdown("""
            # Intelligent Student Performance Prediction System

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

            ### Algorithms

            - Decision Tree
            - Gaussian Naive Bayes
            - Support Vector Machine

            ### Output Categories

            - Low
            - Medium
            - High

            ### Evaluation Metrics

            - Accuracy
            - Precision
            - Recall
            - F1-Score
            - Confusion Matrix

            ### Technologies

            Python, Pandas, NumPy, Scikit-learn,
            Matplotlib, Seaborn and Gradio.

            ### Important Notice

            Predictions are estimates based on the
            available dataset. They should support
            teacher judgement, not replace it.
            """)

    # ================================================
    # FOOTER
    # ================================================

    gr.HTML("""
    <div id="footer-note">

        <hr>

        <b>EduPredict AI</b>

        <br><br>

        Intelligent Student Performance Prediction System

        <br>

        Machine Learning Lab Project

    </div>
    """)


# =====================================================
# 17. RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    demo.queue().launch(

        server_name="127.0.0.1",

        server_port=7860,

        show_error=True

    )
