import pandas as pd
import numpy as np
import random

# --- Configuration ---
NUM_STUDENTS = 200
FILENAME = "student_dropout_data_200.csv"

# Define the student profiles and their distribution
# (High-Achieving, Average, At-Risk)
profile_distribution = [0.35, 0.40, 0.25] # 35% high-achievers, 40% avg, 25% at-risk

# --- Main Data Generation ---
all_student_data = []

print(f"Generating realistic data for {NUM_STUDENTS} students...")

# Assign a profile to each student first
student_profiles = np.random.choice(
    ["High-Achieving", "Average", "At-Risk"],
    NUM_STUDENTS,
    p=profile_distribution
)

for i in range(NUM_STUDENTS):
    profile = student_profiles[i]
    
    # 1. Generate StudentID (Format: 1 to 200)
    student_id = i + 1

    # 2. Generate features based on the profile
    if profile == "High-Achieving":
        # High GPA, few/no failures, high attendance, few late, some activities
        gpa = np.random.normal(loc=9.2, scale=0.4)
        failed_courses = np.random.choice([0, 1], p=[0.95, 0.05])
        attendance = np.random.normal(loc=96, scale=3)
        late_submissions = np.random.poisson(lam=0.5)
        extracurricular = np.random.choice([1, 2, 3], p=[0.3, 0.4, 0.3])
        # Very low chance of dropout
        dropout_status = np.random.choice([0, 1], p=[0.98, 0.02])

    elif profile == "Average":
        # Average GPA, occasional failure, decent attendance, some late, few activities
        gpa = np.random.normal(loc=7.8, scale=0.6)
        failed_courses = np.random.choice([0, 1, 2], p=[0.80, 0.15, 0.05])
        attendance = np.random.normal(loc=85, scale=5)
        late_submissions = np.random.poisson(lam=2)
        extracurricular = np.random.choice([0, 1, 2], p=[0.5, 0.4, 0.1])
        # Moderate chance of dropout
        dropout_status = np.random.choice([0, 1], p=[0.80, 0.20])

    else: # "At-Risk"
        # Low GPA, multiple failures, poor attendance, many late, no activities
        gpa = np.random.normal(loc=6.0, scale=0.8)
        failed_courses = np.random.choice([1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1])
        attendance = np.random.normal(loc=65, scale=8)
        late_submissions = np.random.poisson(lam=6)
        extracurricular = np.random.choice([0, 1], p=[0.9, 0.1])
        # High chance of dropout
        dropout_status = np.random.choice([0, 1], p=[0.3, 0.7])

    # --- 3. Clean and Format Data ---
    
    # Clamp GPA to be within 4.0 (min pass) and 10.0
    gpa = round(np.clip(gpa, 4.0, 10.0), 1)
    
    # Clamp Attendance to be within 40 and 99 (no 100% attendance)
    attendance = int(np.clip(attendance, 40, 99))
    
    # Ensure counts are non-negative integers
    failed_courses = max(0, int(failed_courses))
    late_submissions = max(0, int(late_submissions))
    extracurricular = max(0, int(extracurricular))

    # Add the student's data to our list
    all_student_data.append({
        "StudentID": student_id,
        "GPA": gpa,
        "Failed_Courses": failed_courses,
        "Attendance_Percentage": attendance,
        "Late_Submissions": late_submissions,
        "Extracurricular_Activities": extracurricular,
        "Dropout_Status": dropout_status
    })

# --- 4. Create DataFrame and Save to CSV ---
df = pd.DataFrame(all_student_data)

# Shuffle the dataframe so the profiles aren't grouped together
# We sort by StudentID *after* shuffling to save the CSV in a clean 1-200 order
# but the profiles are still randomly assigned.
df = df.sample(frac=1).reset_index(drop=True)
# Re-assign sequential IDs after shuffling to ensure the final CSV is ordered
df['StudentID'] = range(1, NUM_STUDENTS + 1)
df = df.sort_values(by='StudentID').reset_index(drop=True)


df.to_csv(FILENAME, index=False)

print(f"\nSuccessfully generated '{FILENAME}' with {len(df)} students.")
print("A few rows from the generated data (ordered by StudentID):")
print(df.head())

# Print a summary of the generated data
print("\n--- Data Summary ---")
print(df.describe())
print("\nDropout vs. Stayed Counts:")
print(df['Dropout_Status'].value_counts())

