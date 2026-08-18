from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from model.data_preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

from model.logistic_regression import (
    run_model as run_logistic_regression,
)

from model.decision_tree import (
    run_model as run_decision_tree,
)

from model.knn import (
    run_model as run_knn,
)

from model.naive_bayes import (
    run_model as run_naive_bayes,
)

from model.random_forest import (
    run_model as run_random_forest,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Income Classification ML Project",
    layout="wide",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #1f4e79;
    }

    .subtitle {
        font-size: 20px;
        color: #555555;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="main-title">'
    'Income Classification ML Project'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Prediction dashboard to show whether an individual\'s annual income exceeds $50,000 based on demographic, education, employment and other census-related characteristics.'
    '</div>',
    unsafe_allow_html=True,
)


st.markdown("---")


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        "test_data.csv"
    )

data = load_dataset()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title(
    "Project Information"
)

st.sidebar.info(
    """
    **Dataset:** Income prediction Dataset

    **Instances:** 2,000

    **Features:** 14

    **Task:** Binary Classification

    **Target:** Income > $50K
    """
)


st.sidebar.markdown(
    "### Models"
)

st.sidebar.write(
    "1. Logistic Regression"
)

st.sidebar.write(
    "2. Decision Tree"
)

st.sidebar.write(
    "3. kNN"
)

st.sidebar.write(
    "4. Gaussian Naive Bayes"
)

st.sidebar.write(
    "5. Random Forest"
)
st.sidebar.markdown("---")

st.sidebar.info(
    """
    **Student ID:** 2025ad05071
    **Name:** Prabhu Singarayar
    """
)


# =========================================================
# DATASET SECTION
# =========================================================

st.header(
    "1. Dataset Overview"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Instances",
        data.shape[0]
    )


with col2:

    st.metric(
        "Features",
        14
    )


with col3:

    st.metric(
        "Columns (inc Target)",
        data.shape[1]
    )


with col4:

    st.metric(
        "Target Classes",
        data["income"].nunique()
    )


# =========================================================
# DATASET PREVIEW
# =========================================================

st.subheader(
    "Dataset Preview"
)

display_data = data.head(20).copy()
display_data.columns = (
    display_data.columns
    .str.replace("fnlwgt", "Final Weight")
    .str.replace("education-num", "Education Level")
    .str.replace("_", " ")
    .str.replace("-", " ")
    .str.title()
)

st.dataframe(display_data, use_container_width=True)


# =========================================================
# DATASET INFORMATION
# =========================================================

st.subheader(
    "Feature Information"
)


feature_information = pd.DataFrame(
    {
        "Feature": [
            "Age",
            "Workclass",
            "Final Weight",
            "Education",
            "Education Level",
            "Marital Status",
            "Occupation",
            "Relationship",
            "Race",
            "Sex",
            "Capital Gain",
            "Capital Loss",
            "Hours per Week",
            "Native Country",
        ],

        "Type": [
            "Numeric",
            "Categorical",
            "Numeric",
            "Categorical",
            "Numeric",
            "Categorical",
            "Categorical",
            "Categorical",
            "Categorical",
            "Categorical",
            "Numeric",
            "Numeric",
            "Numeric",
            "Categorical",
        ],
    }
)


st.dataframe(
    feature_information,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# CLASS DISTRIBUTION
# =========================================================

st.subheader(
    "Income Class Distribution"
)


class_counts = (
    data["income"]
    .value_counts()
)


fig, ax = plt.subplots(
    figsize=(8, 5)
)


sns.barplot(
    x=class_counts.index,
    y=class_counts.values,
    hue=class_counts.index,
    palette="Set2",
    legend=False,
    ax=ax,
)


ax.set_xlabel(
    "Income Class"
)

ax.set_ylabel(
    "Number of Records"
)

ax.set_title(
    "Income Distribution"
)


st.pyplot(
    fig
)


# =========================================================
# TRAIN ALL MODELS
# =========================================================

@st.cache_resource
def train_all_models():

    results = {}

    results[
        "Logistic Regression"
    ] = run_logistic_regression()

    results[
        "Decision Tree"
    ] = run_decision_tree()

    results[
        "kNN"
    ] = run_knn()

    results[
        "Naive Bayes"
    ] = run_naive_bayes()

    results[
        "Random Forest"
    ] = run_random_forest()

    return results


with st.spinner(
    "Training all five machine learning models..."
):

    model_results = train_all_models()


# =========================================================
# BUILD COMPARISON TABLE
# =========================================================

comparison_rows = []


for model_name, result in (
    model_results.items()
):

    row = {
        "ML Model Name": model_name,
        **result["metrics"],
    }

    comparison_rows.append(
        row
    )


comparison_df = pd.DataFrame(
    comparison_rows
)


metric_columns = [
    "Accuracy",
    "AUC",
    "Precision",
    "Recall",
    "F1",
    "MCC",
]


comparison_df[
    "Average Score"
] = comparison_df[
    metric_columns
].mean(
    axis=1
)


comparison_df = (
    comparison_df
    .sort_values(
        "Average Score",
        ascending=False
    )
    .reset_index(drop=True)
)

# =========================================================
# MODEL COMPARISON
# =========================================================

st.header(
    "2. Model Performance Comparison"
)


display_df = comparison_df.copy()


for column in (
    metric_columns
    + ["Average Score"]
):

    display_df[column] = (
        display_df[column]
        .round(4)
    )


st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# WINNER
# =========================================================

winner = comparison_df.iloc[0][
    "ML Model Name"
]


winner_score = comparison_df.iloc[0][
    "Average Score"
]


st.success(
    f"🏆 Overall Winner: {winner} "
    f"| Average Score: {winner_score:.4f}"
)


st.caption(
    "Overall winner is determined using the average "
    "of Accuracy, AUC, Precision, Recall, F1 and MCC."
)


# =========================================================
# METRIC BAR CHART
# =========================================================

st.subheader(
    "Model Metric Comparison"
)


chart_df = comparison_df.set_index(
    "ML Model Name"
)[metric_columns]


fig, ax = plt.subplots(
    figsize=(13, 6)
)


chart_df.plot(
    kind="bar",
    ax=ax
)


ax.set_title(
    "Comparison of Six Evaluation Metrics"
)

ax.set_xlabel(
    "Machine Learning Model"
)

ax.set_ylabel(
    "Score"
)

ax.set_ylim(
    0,
    1
)


plt.xticks(
    rotation=20
)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()


st.pyplot(
    fig
)


# =========================================================
# INDIVIDUAL MODEL ANALYSIS
# =========================================================

st.header(
    "3. Individual Model Analysis"
)


tabs = st.tabs(
    list(model_results.keys())
)


for tab, (
    model_name,
    result
) in zip(
    tabs,
    model_results.items()
):

    with tab:

        st.subheader(
            model_name
        )

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------

        metrics = result[
            "metrics"
        ]


        metric_cols = st.columns(6)


        for index, metric in enumerate(
            metric_columns
        ):

            with metric_cols[index]:

                st.metric(
                    metric,
                    f"{metrics[metric]:.4f}"
                )


        # -------------------------------------------------
        # Confusion Matrix
        # -------------------------------------------------

        st.subheader(
            "Confusion Matrix"
        )


        cm = confusion_matrix(
            result["y_test"],
            result["predictions"]
        )


        fig_cm, ax_cm = plt.subplots(
            figsize=(6, 5)
        )


        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[
                "<=50K",
                ">50K"
            ],
            yticklabels=[
                "<=50K",
                ">50K"
            ],
            ax=ax_cm,
        )


        ax_cm.set_xlabel(
            "Predicted"
        )

        ax_cm.set_ylabel(
            "Actual"
        )

        ax_cm.set_title(
            f"{model_name} - Confusion Matrix"
        )


        st.pyplot(
            fig_cm
        )




# =========================================================
# OBSERVATIONS
# =========================================================

st.header(
    "4. Model Observations"
)

st.markdown("**Logistic Regression:** Logistic Regression provides a strong linear classification baseline. After one-hot encoding  the categorical variables and standardizing the numerical variables, the model can identify     important linear relationships between education, employment, demographics and income.")
st.markdown("**Decision Tree:** Decision Tree can capture nonlinear relationships and interactions between features. However, a single decision tree can be sensitive to the training data and can overfit if its complexity is not controlled.")
st.markdown("**KNN:** KNN makes predictions using observations that are close to the test observation. Standardization is important because the numerical variables have different scales. One-hot encoding also increases dimensionality, which can affect distance-based classification.")
st.markdown("**Naive Bayes:** Gaussian Naive Bayes is computationally efficient  and provides a useful probabilistic baseline. However, its conditional-independence assumption  may not fully represent relationships between variables in the Adult Income dataset.")
st.markdown("**Random Forest:** Random Forest is an ensemble model that combines many decision trees. It can capture nonlinear relationships and feature interactions and is generally well suited to structured tabular data.")




# =========================================================
# TRAIN / TEST INFORMATION
# =========================================================

st.subheader(
    "Training and Testing Information"
)


sample_result = next(
    iter(
        model_results.values()
    )
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Total Instances",
        len(data)
    )


with col2:

    st.metric(
        "Training Instances",
        len(
            sample_result["X_train"]
        )
    )


with col3:

    st.metric(
        "Testing Instances",
        len(
            sample_result["X_test"]
        )
    )


with col4:

    st.metric(
        "Features",
        14
    )



st.markdown("---")


# =========================================================
# TEST UPLOADED DATA WITH SELECTED MODEL
# =========================================================

st.header(
    "5. Test model with new data"
)

st.write(
    "Upload a CSV test dataset, select a trained model, "
    "and run predictions on the uploaded data."
)


# =========================================================
# UPLOAD TEST DATA
# =========================================================

uploaded_file = st.file_uploader(
    "Upload Test Data CSV",
    type=["csv"],
    key="test_data_upload"
)


if uploaded_file is not None:

    # -----------------------------------------------------
    # READ UPLOADED FILE
    # -----------------------------------------------------

    try:

        uploaded_data = pd.read_csv(
            uploaded_file
        )

    except Exception as error:

        st.error(
            "Unable to read the uploaded CSV file."
        )

        st.exception(
            error
        )

        st.stop()


    # -----------------------------------------------------
    # UPLOAD SUCCESS
    # -----------------------------------------------------

    st.success(
        f"File uploaded successfully: "
        f"{uploaded_data.shape[0]:,} rows × "
        f"{uploaded_data.shape[1]} columns"
    )


    # -----------------------------------------------------
    # PREVIEW
    # -----------------------------------------------------

    st.subheader(
        "Uploaded Test Data Preview"
    )

    st.dataframe(
        uploaded_data.head(20),
        use_container_width=True,
        hide_index=True
    )


    # =====================================================
    # MODEL SELECTION
    # =====================================================

    st.subheader(
        "Select Machine Learning Model"
    )


    selected_model_name = st.selectbox(
        "Choose a model",
        options=list(
            model_results.keys()
        ),
        key="selected_model"
    )


    # Get selected fitted pipeline

    selected_model = model_results[
        selected_model_name
    ]["model"]


    # Show selected model

    st.info(
        f"Selected Model: **{selected_model_name}**"
    )


    # =====================================================
    # RUN MODEL BUTTON
    # =====================================================

    run_model_button = st.button(
        "▶ Run Model on Uploaded Data",
        type="primary",
        key="run_uploaded_model"
    )


    if run_model_button:

        # -------------------------------------------------
        # VALIDATE FEATURES
        # -------------------------------------------------

        missing_columns = [
            column
            for column in FEATURE_COLUMNS
            if column not in uploaded_data.columns
        ]


        if missing_columns:

            st.error(
                "The uploaded file is missing "
                "the following required columns:"
            )

            st.write(
                missing_columns
            )

            st.stop()


        # -------------------------------------------------
        # CREATE INPUT DATA
        # -------------------------------------------------

        X_uploaded = uploaded_data[
            FEATURE_COLUMNS
        ].copy()


        # -------------------------------------------------
        # RUN PREDICTION
        # -------------------------------------------------

        try:

            predictions = (
                selected_model.predict(
                    X_uploaded
                )
            )


            probabilities = (
                selected_model.predict_proba(
                    X_uploaded
                )[:, 1]
            )


        except Exception as error:

            st.error(
                f"Unable to run "
                f"{selected_model_name} "
                "on the uploaded data."
            )

            st.exception(
                error
            )

            st.stop()


        # =================================================
        # PREDICTION RESULTS
        # =================================================

        st.subheader(
            f"{selected_model_name} - Prediction Results"
        )


        prediction_results = (
            uploaded_data.copy()
        )


        prediction_results[
            "Predicted Income"
        ] = predictions


        prediction_results[
            "Probability >50K"
        ] = probabilities


        # Convert 0/1 to readable labels

        prediction_results[
            "Predicted Income"
        ] = (
            prediction_results[
                "Predicted Income"
            ]
            .map(
                {
                    0: "<=50K",
                    1: ">50K"
                }
            )
        )


        # -------------------------------------------------
        # DISPLAY RESULTS
        # -------------------------------------------------

        st.dataframe(
            prediction_results,
            use_container_width=True,
            hide_index=True
        )


        # =================================================
        # PREDICTION SUMMARY
        # =================================================

        st.subheader(
            "Prediction Summary"
        )


        total_predictions = (
            len(predictions)
        )


        predictions_below = (
            predictions == 0
        ).sum()


        predictions_above = (
            predictions == 1
        ).sum()


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Total Predictions",
                total_predictions
            )


        with col2:

            st.metric(
                "Predicted <=50K",
                predictions_below
            )


        with col3:

            st.metric(
                "Predicted >50K",
                predictions_above
            )


        # =================================================
        # PREDICTION DISTRIBUTION
        # =================================================

        st.subheader(
            "Prediction Distribution"
        )


        prediction_counts = (
            pd.Series(predictions)
            .map(
                {
                    0: "<=50K",
                    1: ">50K"
                }
            )
            .value_counts()
        )


        fig_prediction, ax_prediction = (
            plt.subplots(
                figsize=(8, 5)
            )
        )


        sns.barplot(
            x=prediction_counts.index,
            y=prediction_counts.values,
            hue=prediction_counts.index,
            palette="Set2",
            legend=False,
            ax=ax_prediction,
        )


        ax_prediction.set_xlabel(
            "Predicted Income"
        )

        ax_prediction.set_ylabel(
            "Number of Records"
        )

        ax_prediction.set_title(
            f"{selected_model_name} - "
            "Prediction Distribution"
        )


        st.pyplot(
            fig_prediction
        )


        # =================================================
        # EVALUATION
        # =================================================

        if TARGET_COLUMN in uploaded_data.columns:

            st.subheader(
                "Updated Model Performance"
            )


            # Convert uploaded target to 0/1

            y_uploaded = (
                uploaded_data[
                    TARGET_COLUMN
                ]
                .astype(str)
                .str.strip()
                .str.replace(
                    ">50K.",
                    ">50K",
                    regex=False
                )
                .str.replace(
                    "<=50K.",
                    "<=50K",
                    regex=False
                )
                .str.replace(
                    ".",
                    "",
                    regex=False
                )
                .eq(">50K")
                .astype(int)
            )


            # -------------------------------------------------
            # METRICS
            # -------------------------------------------------

            accuracy = accuracy_score(
                y_uploaded,
                predictions
            )


            auc = roc_auc_score(
                y_uploaded,
                probabilities
            )


            precision = precision_score(
                y_uploaded,
                predictions,
                zero_division=0
            )


            recall = recall_score(
                y_uploaded,
                predictions,
                zero_division=0
            )


            f1 = f1_score(
                y_uploaded,
                predictions,
                zero_division=0
            )


            mcc = matthews_corrcoef(
                y_uploaded,
                predictions
            )


            # -------------------------------------------------
            # DISPLAY METRICS
            # -------------------------------------------------

            metric_cols = st.columns(6)


            metrics = {
                "Accuracy": accuracy,
                "AUC": auc,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "MCC": mcc,
            }


            for index, (
                metric_name,
                metric_value
            ) in enumerate(
                metrics.items()
            ):

                with metric_cols[index]:

                    st.metric(
                        metric_name,
                        f"{metric_value:.4f}"
                    )


            # =================================================
            # CONFUSION MATRIX
            # =================================================

            st.subheader(
                "Confusion Matrix"
            )


            cm = confusion_matrix(
                y_uploaded,
                predictions,
                labels=[0, 1]
            )


            fig_cm, ax_cm = plt.subplots(
                figsize=(6, 5)
            )


            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=[
                    "<=50K",
                    ">50K"
                ],
                yticklabels=[
                    "<=50K",
                    ">50K"
                ],
                ax=ax_cm,
            )


            ax_cm.set_xlabel(
                "Predicted"
            )

            ax_cm.set_ylabel(
                "Actual"
            )

            ax_cm.set_title(
                f"{selected_model_name} - "
                "Confusion Matrix"
            )


            st.pyplot(
                fig_cm


            )


        else:

            st.info(
                "The uploaded CSV does not contain "
                "the 'income' column. Predictions are "
                "available, but evaluation metrics cannot "
                "be calculated."
            )


        # =================================================
        # DOWNLOAD PREDICTIONS
        # =================================================

        st.subheader(
            "Download Predictions"
        )


        csv_output = (
            prediction_results
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            )
        )


        st.download_button(
            label="Download Predictions CSV",
            data=csv_output,
            file_name=(
                selected_model_name
                .lower()
                .replace(
                    " ",
                    "_"
                )
                + "_predictions.csv"
            ),
            mime="text/csv",
            key="download_prediction_results"
        )


            









# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

