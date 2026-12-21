import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------
# Generate the 1,000 students with NumPy

np.random.seed(42)
n_students = 1000

# --------------------------------------------------
# 2. Create latent student characteristics
# --------------------------------------------------

# Three underlying dimensions
engagement = np.random.normal(0, 1, n_students)
assessment = np.random.normal(0, 1, n_students)
consistency = np.random.normal(0, 1, n_students)


# --------------------------------------------------
# 3. Generate Canvas-like behavioral variables
# --------------------------------------------------

# LMS activity
login_frequency = (
    12
    + 5 * engagement
    + np.random.normal(0, 3, n_students)
)

session_count = (
    18
    + 7 * engagement
    + np.random.normal(0, 4, n_students)
)

learning_minutes = (
    300
    + 120 * engagement
    + 50 * consistency
    + np.random.normal(0, 60, n_students)
)

videos_watched = (
    12
    + 5 * engagement
    + 2 * consistency
    + np.random.normal(0, 3, n_students)
)

# Assignment behavior
assignments_submitted = (
    7
    + 1.5 * engagement
    + 2 * consistency
    + np.random.normal(0, 1, n_students)
)

assignment_completion_rate = (
    70
    + 8 * engagement
    + 12 * consistency
    + np.random.normal(0, 7, n_students)
)

# Assessment behavior
quiz_attempts = (
    5
    + 1.5 * engagement
    + 3 * assessment
    + np.random.normal(0, 1.5, n_students)
)

quiz_score = (
    70
    + 5 * engagement
    + 12 * assessment
    + 8 * consistency
    + np.random.normal(0, 7, n_students)
)

# Discussion activity
discussion_posts = (
    4
    + 2 * engagement
    + 1 * assessment
    + np.random.normal(0, 1.5, n_students)
)

# Course progress
course_progress = (
    75
    + 8 * engagement
    + 12 * consistency
    + np.random.normal(0, 8, n_students)
)

# Late submissions
late_submission_count = (
    3
    - 0.5 * engagement
    - 1.5 * consistency
    + np.random.normal(0, 1, n_students)
)


# --------------------------------------------------
# 4. Clip variables to realistic ranges
# --------------------------------------------------

login_frequency = np.clip(login_frequency, 1, 35)
session_count = np.clip(session_count, 1, 50)
learning_minutes = np.clip(learning_minutes, 30, 1200)
videos_watched = np.clip(videos_watched, 0, 40)

assignments_submitted = np.clip(
    np.round(assignments_submitted), 0, 12
).astype(int)

assignment_completion_rate = np.clip(
    assignment_completion_rate, 0, 100
)

quiz_attempts = np.clip(
    np.round(quiz_attempts), 0, 20
).astype(int)

quiz_score = np.clip(quiz_score, 0, 100)

discussion_posts = np.clip(
    np.round(discussion_posts), 0, 20
).astype(int)

course_progress = np.clip(
    course_progress, 0, 100
)

late_submission_count = np.clip(
    np.round(late_submission_count), 0, 8
).astype(int)


# --------------------------------------------------
# 5. Create outcome variable
# --------------------------------------------------

final_grade = (
    55
    + 8 * engagement
    + 12 * assessment
    + 10 * consistency
    + np.random.normal(0, 7, n_students)
)

final_grade = np.clip(final_grade, 0, 100)


# --------------------------------------------------
# 6. Create DataFrame
# --------------------------------------------------

df = pd.DataFrame({
    "student_id": np.arange(100001, 100001 + n_students),

    "login_frequency": login_frequency,
    "session_count": session_count,
    "learning_minutes": learning_minutes,
    "videos_watched": videos_watched,

    "assignments_submitted": assignments_submitted,
    "assignment_completion_rate": assignment_completion_rate,

    "quiz_attempts": quiz_attempts,
    "quiz_score": quiz_score,

    "discussion_posts": discussion_posts,

    "course_progress": course_progress,
    "late_submission_count": late_submission_count,

    "final_grade": final_grade
})


# --------------------------------------------------
# 7. Round floating-point variables to 3 decimals
# --------------------------------------------------

float_columns = df.select_dtypes(
    include=["float32", "float64"]
).columns

df[float_columns] = df[float_columns].round(3)


# --------------------------------------------------
# 8. Save dataset
# --------------------------------------------------

df.to_csv(
    "../data/learning_analytics_data.csv",
    index=False
)

print(df.head())
print()
print(df.shape)