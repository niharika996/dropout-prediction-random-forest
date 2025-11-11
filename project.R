# --- 1.1: Install and Load Packages ---

# Install packages (only need to run this once)
install.packages("dplyr")        # For data manipulation (like select)
install.packages("ggplot2")      # For data visualization
install.packages("randomForest") # For our main algorithm
install.packages("caret")        # For data splitting and model evaluation

# Load the libraries for this session
library(dplyr)
library(ggplot2)
library(randomForest)
library(caret)

# --- 1.2: Load the Data ---

# Load the CSV file into a data frame called 'student_data'
file_path <- "C:\\Users\\NIHARIKA\\das\\student_dropout_data_200.csv"
student_data <- read.csv(file_path)

# Print the first 6 rows to confirm it loaded correctly
print("Data loaded successfully:")
head(student_data)

# --- 1.3: Inspect the Data ---

# Check the structure and variable types
# Look for: 'data.frame', 200 obs., and 7 variables
# Check that GPA is 'num' and others are 'int'
print("Data Structure:")
str(student_data)

# Get a statistical summary
# Look for: Sane min/max values (e.g., GPA 4-10, Attendance 40-99)
print("Data Summary:")
summary(student_data)

# Check for any missing values (NA)
# This should return 0 for all columns
print("Missing Values:")
colSums(is.na(student_data))
# --- 1.4: Prepare Data for Modeling ---

# 1. Convert the 'Dropout_Status' column from integer (0, 1) to a factor
student_data$Dropout_Status <- factor(student_data$Dropout_Status, 
                                      levels = c(0, 1), 
                                      labels = c("Stayed", "Dropout"))

# 2. Create a new data frame 'model_data' without the StudentID
model_data <- select(student_data, -StudentID)

# 3. Verify our final, clean data
print("Structure of the final data for modeling:")
str(model_data)

print("First few rows of modeling data:")
head(model_data)

# --- 2.1: Data Partitioning ---

# Set a 'random seed'. This makes your split reproducible.
# Anyone who runs your code with seed 42 will get the same 'random' split.
set.seed(42)

# Create an index for the rows that will be in the training set
# We're splitting 'model_data'
# We look at the 'Dropout_Status' column for the stratification (y = ...)
# We want 70% of the data in the training set (p = 0.7)
train_index <- createDataPartition(y = model_data$Dropout_Status, 
                                   p = 0.7, 
                                   list = FALSE)

# Create the training set by taking the rows *in* the index
train_data <- model_data[train_index, ]

# Create the test set by taking the rows *not in* the index
test_data <- model_data[-train_index, ]

# --- Check our work ---
print("Original data dimensions:")
dim(model_data)

print("Training data dimensions (should be 70% of rows):")
dim(train_data)

print("Test data dimensions (should be 30% of rows):")
dim(test_data)

# --- 2.2: Data Visualization ---

# Plot 1: GPA vs. Dropout Status (Boxplot)
ggplot(model_data, aes(x = Dropout_Status, y = GPA, fill = Dropout_Status)) +
  geom_boxplot() +
  labs(title = "Student GPA by Dropout Status",
       x = "Status",
       y = "Grade Point Average (GPA)") +
  theme_minimal()

# Plot 2: Attendance vs. Dropout Status (Boxplot)
ggplot(model_data, aes(x = Dropout_Status, y = Attendance_Percentage, fill = Dropout_Status)) +
  geom_boxplot() +
  labs(title = "Student Attendance by Dropout Status",
       x = "Status",
       y = "Attendance (%)") +
  theme_minimal()

# --- 3.1: Train the Random Forest Model ---

# Set the seed again for reproducibility of the *model training*
set.seed(42)

# Train the model
# We use 'train_data' to build it
rf_model <- randomForest(
  formula = Dropout_Status ~ .,  # Predict Dropout_Status using all other features
  data = train_data,             # The data to learn from
  ntree = 500,                   # Number of decision trees to build (500 is a good default)
  importance = TRUE              # Save feature importance data
)

# --- 3.2: View the Model Summary ---

# Print the model object
# This gives us a high-level summary
print(rf_model)


# --- 4.1: Make Predictions ---

# Use our trained 'rf_model' to predict the class of the 'test_data'
predictions <- predict(rf_model, newdata = test_data)

# --- 4.2: Create the Final Confusion Matrix ---

# Use the 'confusionMatrix' function from the 'caret' package
# This gives us a *much more detailed* report
# We compare our 'predictions' against the true 'test_data$Dropout_Status'
eval_matrix <- confusionMatrix(data = predictions, 
                               reference = test_data$Dropout_Status)

# Print the full evaluation
print(eval_matrix)

# --- 5.1: Get Importance Scores ---

# Extract the importance data from our trained model
importance_data <- importance(rf_model)

# Print the importance data
# This table shows two different metrics for importance
print("Feature Importance Scores:")
print(importance_data)

# --- 5.2: Create the Importance Plot ---

# Generate the variable importance plot
varImpPlot(rf_model, 
           main = "Feature Importance for Dropout Prediction")
