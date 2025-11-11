# Student Dropout Risk Predictor

This academic project demonstrates a complete data science pipeline in R for predicting student dropout risk. It includes synthetic data generation, exploratory data analysis (EDA), and building a Random Forest classification model. The model is evaluated for accuracy and interpreted using feature importance to identify key predictors of student attrition.

## Table of Contents
- [Project Overview](#project-overview)
- [The Dataset](#the-dataset)
- [Methodology](#methodology)
- [Model Performance & Results](#model-performance--results)
- [Key Findings & Feature Importance](#key-findings--feature-importance)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)

## Project Overview
The goal of this project is to identify students who are at a high risk of dropping out of university. By analyzing academic performance, attendance, and engagement metrics, we can build a predictive model. This model could help universities intervene early and provide support to at-risk students.

## The Dataset
The dataset (`student_dropout_data_200.csv`) is a synthetically generated file containing 200 student records. It was designed to mimic realistic university data and contains the following features:

- **StudentID**: A unique identifier for each student.
- **GPA**: Grade Point Average on a 10.0 scale.
- **Failed_Courses**: Number of courses failed in the previous semester.
- **Attendance_Percentage**: The student's overall attendance rate.
- **Late_Submissions**: Total count of assignments submitted past the deadline.
- **Extracurricular_Activities**: The number of official clubs or groups the student is part of.
- **Dropout_Status**: The target variable. 1 (Dropout) or 0 (Stayed).

## Methodology
The project follows a standard data science workflow:

1. **Data Preparation**: Loaded the data, checked for missing values, and converted the target variable `Dropout_Status` into a factor for classification.
2. **Data Partitioning**: The data was split into a 70% Training Set (to teach the model) and a 30% Test Set (to evaluate it). A stratified split was used to ensure both sets had a similar ratio of "Dropout" to "Stayed" students.
3. **Exploratory Data Analysis (EDA)**: Used `ggplot2` to create boxplots, which confirmed a strong visual correlation between low GPA/Attendance and a "Dropout" status.
4. **Model Training**: A Random Forest algorithm (from the `randomForest` package) was trained on the `train_data` using 500 trees.
5. **Model Evaluation**: The trained model's performance was measured against the unseen `test_data` using a confusion matrix.

## Model Performance & Results
The model's performance on the unseen 30% test set was as follows:

- **Overall Accuracy**: 84.75%
  - This shows the model's overall correctness on all predictions.

- **The "Real" Performance (Sensitivity)**:
  - **Sensitivity for "Stayed" (95.2%)**: The model was excellent at correctly identifying students who would stay.
  - **Sensitivity for "Dropout" (58.8%)**: This is the key metric. The model successfully identified 58.8% of the students who were truly at risk of dropping out. It missed 41.2% of at-risk students (False Negatives), which is the primary area for future improvement.

## Key Findings & Feature Importance
The Random Forest model allowed us to rank the features by their predictive power. The analysis (using `MeanDecreaseAccuracy`) revealed that dropout risk is driven by a combination of factors, not just academics.

The most important predictors were:

1. **Extracurricular_Activities** (Score: 16.75): A student's social and academic engagement with the university community was the strongest predictor.
2. **GPA** (Score: 15.62): Raw academic performance was the second most important factor.
3. **Late_Submissions** (Score: 14.57): Behavioral habits (like time management) were a stronger predictor than simple attendance.
4. **Attendance_Percentage** (Score: 8.51): Still a useful predictor, but less important than the top three.
5. **Failed_Courses** (Score: 6.83): The least important feature, likely because GPA already captures the information about failed courses.

## How to Run
1. Ensure you have R and RStudio installed.
2. Place the `student_dropout_data_200.csv` file in the same directory as your R script.
3. Install the required packages (see below).
4. Run the R script from top to bottom to reproduce the analysis.

## Technologies Used
- **Language**: R
- **Key R Packages**:
  - `dplyr`: For data manipulation
  - `ggplot2`: For data visualization
  - `caret`: For data partitioning and model evaluation
  - `randomForest`: For the classification algorithm and feature importance
- **Data Generation**: Python (using pandas and numpy)
