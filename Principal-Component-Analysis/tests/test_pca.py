"""Tests for the Learning Analytics PCA notebook.

Run from the project root:
    pytest -q

Expected project layout:
    data/learning_analytics_data.csv
    tests/test_pca.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "learning_analytics_data.csv"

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
OUTCOME = "final_grade"

VALID_RANGES = {
    "login_frequency": (1, 35),
    "session_count": (1, 50),
    "learning_minutes": (30, 1200),
    "videos_watched": (0, 40),
    "assignments_submitted": (0, 12),
    "assignment_completion_rate": (0, 100),
    "quiz_attempts": (0, 20),
    "quiz_score": (0, 100),
    "discussion_posts": (0, 20),
    "course_progress": (0, 100),
    "late_submission_count": (0, 8),
    "final_grade": (0, 100),
}


@pytest.fixture(scope="module")
def data():
    """Load the dataset used by the notebook."""
    if not DATA_PATH.exists():
        pytest.fail(
            f"Dataset not found: {DATA_PATH}. "
            "Place learning_analytics_data.csv in the project's data/ folder."
        )
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="module")
def standardized_features(data):
    """Return the 11 notebook PCA features after Z-score standardization."""
    X = data[PCA_FEATURES].astype(float)
    return StandardScaler().fit_transform(X)


def test_dataset_has_expected_rows_and_columns(data):
    assert len(data) == 1000
    assert set(PCA_FEATURES + [OUTCOME]).issubset(data.columns)


def test_student_ids_are_unique_when_present(data):
    if "student_id" in data.columns:
        assert data["student_id"].is_unique


def test_dataset_has_no_missing_or_non_finite_pca_values(data):
    X = data[PCA_FEATURES + [OUTCOME]]
    assert not X.isna().any().any()
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_pca_features_are_not_constant(data):
    assert data[PCA_FEATURES].nunique(dropna=False).gt(1).all()


@pytest.mark.parametrize("column,bounds", VALID_RANGES.items())
def test_values_are_within_documented_ranges(data, column, bounds):
    lower, upper = bounds
    assert data[column].between(lower, upper).all(), (
        f"{column} contains values outside [{lower}, {upper}]"
    )


def test_standardized_features_have_zero_mean_and_unit_population_std(
    standardized_features,
):
    np.testing.assert_allclose(
        standardized_features.mean(axis=0), 0, atol=1e-10
    )
    np.testing.assert_allclose(
        standardized_features.std(axis=0, ddof=0), 1, atol=1e-10
    )


def test_covariance_matrix_is_symmetric_and_positive_semidefinite(
    standardized_features,
):
    covariance = np.cov(standardized_features, rowvar=False)
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-10


def test_manual_eigendecomposition_reconstructs_covariance(
    standardized_features,
):
    covariance = np.cov(standardized_features, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    reconstructed = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    np.testing.assert_allclose(reconstructed, covariance, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        eigenvectors.T @ eigenvectors,
        np.eye(len(PCA_FEATURES)),
        rtol=1e-10,
        atol=1e-10,
    )


def test_explained_variance_ratios_sum_to_one(standardized_features):
    covariance = np.cov(standardized_features, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    ratios = eigenvalues / eigenvalues.sum()

    assert np.all(ratios >= -1e-12)
    assert ratios.sum() == pytest.approx(1.0, abs=1e-12)


def test_three_components_retain_expected_variance(standardized_features):
    covariance = np.cov(standardized_features, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    cumulative_top_three = eigenvalues[:3].sum() / eigenvalues.sum()

    # The notebook reports approximately 82.29% for its fixed-seed dataset.
    assert cumulative_top_three == pytest.approx(0.8229, abs=0.01)
    assert cumulative_top_three >= 0.80


def test_manual_pca_matches_sklearn_after_sign_alignment(standardized_features):
    covariance = np.cov(standardized_features, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    manual_scores = standardized_features @ eigenvectors[:, :3]

    sklearn_pca = PCA(n_components=3)
    sklearn_scores = sklearn_pca.fit_transform(standardized_features)

    manual_evr = eigenvalues[:3] / eigenvalues.sum()
    np.testing.assert_allclose(
        manual_evr,
        sklearn_pca.explained_variance_ratio_,
        rtol=1e-10,
        atol=1e-12,
    )

    # Eigenvectors may differ by sign; align each PC before comparing scores.
    aligned_scores = manual_scores.copy()
    for component in range(3):
        if np.dot(aligned_scores[:, component], sklearn_scores[:, component]) < 0:
            aligned_scores[:, component] *= -1

    np.testing.assert_allclose(
        aligned_scores, sklearn_scores, rtol=1e-9, atol=1e-10
    )


def test_outcome_is_not_part_of_pca_input(data):
    assert OUTCOME not in PCA_FEATURES
    assert len(PCA_FEATURES) == 11
