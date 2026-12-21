from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Learning Analytics | PCA Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHART_DIR = BASE_DIR / "outputs" / "charts"
TABLE_DIR = BASE_DIR / "outputs" / "tables"

# These are the 11 input features used to fit PCA in the notebook.
PCA_FEATURES = [
    "login_frequency",
    "session_count",
    "learning_minutes",
    "videos_watched",
    "assignments_submitted",
    "assignment_completion_rate",
    "quiz_attempts",
    "quiz_score",
    "discussion_posts",
    "course_progress",
    "late_submission_count",
]


# --------------------------------------------------
# LOAD DATA AND SUPPORTING OUTPUTS
# --------------------------------------------------

@st.cache_data
def load_dataset():
    path = DATA_DIR / "learning_analytics_data.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


@st.cache_data
def load_table(filename):
    path = TABLE_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return None


df = load_dataset()


# --------------------------------------------------
# DASHBOARD CONFIGURATION
# Filenames below match the files saved by the notebook.
# --------------------------------------------------

sections = {
    "Executive Summary": {
        "description": "An overview of the synthetic student learning analytics dataset.",
        "charts": [],
        "tables": [
            "descriptive_statistics_for_pca_variables.csv",
            "grade_correlations.csv",
        ],
    },

    "Learning Behavior": {
        "description": "Explore simulated student engagement, learning activity, and performance patterns.",
        "charts": [
            "data_distribution_plots.png",
            "learning_time_vs_final_grade.png",
            "course_progress_vs_final_grade.png",
        ],
        "tables": [],
    },

    "Correlation Analysis": {
        "description": "Examine relationships among learning variables and identify potentially redundant features.",
        "charts": [
            "correlation_matrix_learning_analytics.png",
            "correlation_with_final_grade.png",
        ],
        "tables": [
            "grade_correlations.csv",
            "check_for_multicollinearity.csv",
        ],
    },

    "Principal Component Analysis": {
        "description": "Explore feature standardization, covariance, eigen-decomposition, and explained variance.",
        "charts": [
            "covariance_matrix_standardized_learning_analytics_features.png",
            "scree_plot.png",
            "cumulative_explained_variance.png",
            "pca_loadings_heatmap.png",
        ],
        "tables": [
            "standardize_features.csv",
            "eigenvalues.csv",
            "eigenvectors.csv",
            "explained_variance_ratio.csv",
            "manual_loadings.csv",
            "pca_matrix.csv",
        ],
    },

    "Performance Insights": {
        "description": "Explore how the principal component scores relate to final grades and examine exploratory KMeans clusters.",
        "charts": [
            "pca_components_by_final_grade.png",
            "pairplot_of_pca_components.png",
        ],
        "tables": [
            "pca_transformation.csv",
            "sklearn_loadings.csv",
            "pca_kmeans.csv",
        ],
    },

    "Key Findings": {
        "description": "A concise summary of the main exploratory findings and PCA results.",
        "charts": [],
        "tables": [],
    },

}


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Learning Analytics")
st.sidebar.caption("Principal Component Analysis")

selected_section = st.sidebar.radio(
    "Explore the data story",
    list(sections.keys()),
)

st.sidebar.divider()
st.sidebar.info(
    "Explore simulated student learning behavior, feature relationships, "
    "PCA results, and exploratory performance patterns."
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    "<h1 style='text-align: center;'>📊 Learning Analytics</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<h3 style='text-align: center;'>Discovering Patterns in Student Learning and Performance</h3>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center;'>An interactive data story using exploratory data analysis, "
    "Principal Component Analysis, and KMeans clustering.</p>",
    unsafe_allow_html=True,
)
st.divider()


# --------------------------------------------------
# EXECUTIVE SUMMARY
# --------------------------------------------------

if selected_section == "Executive Summary":
    st.subheader("Student Learning Overview")

    if df.empty:
        st.error(
            "Dataset not found. Confirm that "
            "`data/learning_analytics_data.csv` exists in the project folder."
        )
        st.stop()

    st.markdown(
        "This project analyzes a **synthetic dataset of 1,000 student records** "
        "designed to represent learning-management-system engagement, "
        "assessment activity, and course performance. Eleven learning-behavior "
        "and assessment features are standardized and analyzed using a "
        "**manually implemented PCA workflow with NumPy**, with results "
        "compared against scikit-learn. The resulting principal component "
        "scores are explored in relation to `final_grade`, which is kept "
        "outside the PCA input features, and are also used for exploratory "
        "KMeans clustering. Because the data is simulated, the patterns are "
        "demonstrative and should not be treated as evidence about real students."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Student Records", f"{len(df):,}")
    col2.metric("PCA Input Features", len(PCA_FEATURES))
    col3.metric("Missing Values", f"{df.isna().sum().sum():,}")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), width="stretch")

    st.caption(
        "The student identifier and final grade are not included among the "
        "11 features used to fit PCA."
    )


# --------------------------------------------------
# SECTION DESCRIPTION
# --------------------------------------------------

section = sections[selected_section]

if selected_section != "Executive Summary":
    st.subheader(selected_section)
    st.write(section["description"])

if selected_section == "Key Findings":
    st.markdown(
        """
        **Dataset and exploratory analysis**

        - The notebook analyzes **1,000 synthetic student records** using **11 standardized learning-behavior and assessment features**.
        - In this generated dataset, `final_grade` has its strongest positive correlation with `quiz_score` (**r = 0.824**), followed by `quiz_attempts` (**r = 0.684**) and `assignments_submitted` (**r = 0.615**).
        - `late_submission_count` has a moderate negative correlation with `final_grade` (**r = -0.492**).
        - Several input features are correlated with one another. For example, `assignments_submitted` and `assignment_completion_rate` have a strong positive relationship (**r ≈ 0.824**), indicating overlapping information.

        **PCA results**

        - **PC1** explains approximately **55.68%** of the variance, **PC2** explains **14.69%**, and **PC3** explains **11.92%**.
        - Together, the first three components retain approximately **82.29%** of the variance in the 11 standardized input features, reducing the representation from 11 variables to 3 components.
        - The manual NumPy implementation agrees with scikit-learn. After aligning component signs, the maximum absolute difference between transformation scores is on the order of **10⁻¹⁴**, consistent with floating-point rounding.
        - KMeans clustering is performed on the three standardized PCA scores as an exploratory visualization. The three clusters are not validated student categories.

        **Interpretation note:** These findings describe the synthetic dataset only. Explained variance is the variance retained from the PCA input features; it is not the percentage of final-grade performance explained or predicted. Correlations do not establish causation.
        """
    )

    # --------------------------------------------------
    # CONCLUSION
    # --------------------------------------------------

    st.divider()
    st.subheader("Conclusion")

    st.markdown(
        """
        This project demonstrates a manual Principal Component Analysis workflow using NumPy, including feature selection, exploratory analysis, standardization, covariance calculation, eigen-decomposition, explained-variance analysis, and transformation into principal component scores.

        The first three principal components retain approximately **82.29%** of the total variance across the 11 standardized learning analytics features. The manual implementation was validated against scikit-learn, with explained-variance ratios and sign-aligned transformation scores matching within floating-point precision.

        Overall, the project illustrates how numerical linear algebra and PCA can provide a more compact representation of correlated learning analytics variables. The component interpretations and KMeans results remain exploratory because the dataset is synthetic. They should not be generalized to real students or production learning-management systems without validation on real-world data and review by relevant domain experts.
        """
    )
# --------------------------------------------------
# DISPLAY PNG CHARTS
# --------------------------------------------------

# Detailed, multi-panel charts are displayed individually to keep labels
# readable. Simpler charts are paired in two-column rows.
DETAILED_CHARTS = {
    "data_distribution_plots.png",
    "correlation_matrix_learning_analytics.png",
    "covariance_matrix_standardized_learning_analytics_features.png",
    "pca_loadings_heatmap.png",
    "pairplot_of_pca_components.png",
}


def display_chart(filename, width=650):
    chart_path = CHART_DIR / filename

    if chart_path.exists():
        chart_title = chart_path.stem.replace("_", " ").title()
        st.markdown(f"**{chart_title}**")
        st.image(str(chart_path), width=width)
    else:
        st.warning(f"Chart not found: {filename}")


if section["charts"]:
    st.subheader("Visual Exploration")

    charts = section["charts"]
    i = 0

    while i < len(charts):
        filename = charts[i]

        if filename in DETAILED_CHARTS:
            display_chart(filename, width=650)
            i += 1

        elif i + 1 < len(charts) and charts[i + 1] not in DETAILED_CHARTS:
            left, right = st.columns(2)

            with left:
                display_chart(filename, width=450)

            with right:
                display_chart(charts[i + 1], width=450)

            i += 2

        else:
            display_chart(filename, width=550)
            i += 1


# --------------------------------------------------
# DISPLAY INTERACTIVE KMEANS CHART
# --------------------------------------------------

if selected_section == "Performance Insights":
    cluster_data = load_table("pca_kmeans.csv")

    required_columns = {"PC1", "PC2", "PC3", "final_grade", "cluster"}

    if (
        cluster_data is not None
        and not cluster_data.empty
        and required_columns.issubset(cluster_data.columns)
    ):
        st.subheader("Interactive KMeans Clusters")
        st.caption(
            "Rotate the three-dimensional PCA representation and hover "
            "over points to inspect their final-grade values."
        )

        cluster_data = cluster_data.copy()
        cluster_data["cluster"] = cluster_data["cluster"].astype(str)

        fig = px.scatter_3d(
            cluster_data,
            x="PC1",
            y="PC2",
            z="PC3",
            color="cluster",
            color_discrete_map={
                "0": "#FF4B4B",
                "1": "#00CC96",
                "2": "#636EFA",
            },
            hover_data=["final_grade"],
            title="KMeans Clusters on PCA Components",
            template="plotly_white",
        )

        fig.update_traces(marker=dict(size=4, opacity=0.85))

        fig.update_layout(
            width=750,
            height=500,
            margin=dict(l=10, r=10, t=50, b=10),
        )

        st.plotly_chart(fig, width="content")

    else:
        st.warning("KMeans cluster data is missing or incomplete.")


# --------------------------------------------------
# DISPLAY TABLES
# --------------------------------------------------

if section["tables"]:
    st.subheader("Supporting Analytical Results")

    for filename in section["tables"]:
        with st.expander(
            filename.replace("_", " ").replace(".csv", "").title()
        ):
            table = load_table(filename)

            if table is not None:
                st.dataframe(table, width="stretch")

                st.download_button(
                    label="Download CSV",
                    data=table.to_csv(index=False),
                    file_name=filename,
                    mime="text/csv",
                    key=f"download_{selected_section}_{filename}",
                )
            else:
                st.warning(f"Table not found: {filename}")


# --------------------------------------------------
# INTERACTIVE DATA EXPLORER
# --------------------------------------------------

if selected_section == "Learning Behavior" and not df.empty:
    st.divider()
    st.subheader("Interactive Data Explorer")

    numeric_columns = [
        col for col in PCA_FEATURES + ["final_grade"]
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
    ]

    if numeric_columns:
        selected_variable = st.selectbox(
            "Choose a learning variable",
            numeric_columns,
        )

        fig = px.histogram(
            df,
            x=selected_variable,
            title=f"Distribution of {selected_variable}",
            template="plotly_white",
        )

        fig.update_layout(
            width=600,
            height=350,
            margin=dict(l=30, r=20, t=50, b=30),
        )

        st.plotly_chart(fig, width="content")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "Learning Analytics Dashboard"
)

