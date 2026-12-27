
# ============================================================
# CUSTOMER CHURN PREDICTION USING MACHINE LEARNING
# ============================================================
# Project Workflow:
# 1. Import Libraries
# 2. Load and Understand Dataset
# 3. Separate Features and Target
# 4. Identify Numerical and Categorical Columns
# 5. Split Dataset into Training and Testing Sets
# 6. Handle Missing Values and Scale Features
# 7. Encode Categorical Features
# 8. Train Models With and Without PCA
# 9. Compare Model Performance
# 10. Perform Hyperparameter Tuning using GridSearchCV
# 11. Evaluate the Best Model
# 12. Visualize Confusion Matrix
# 13. Save and Load the Trained Model


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# STEP 2: LOAD AND UNDERSTAND THE DATASET
# ============================================================

df = pd.read_csv("customer_churn_pca_5000.csv")

# Display basic information about the dataset
print("Shape of Dataset:", df.shape)

print("\nRandom 5 Rows:")
print(df.sample(5))

# Check missing values in each column
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Check the percentage of customers who churned
print("\nChurn Percentage:")
print(df['Churn'].value_counts(normalize=True) * 100)


# ============================================================
# STEP 3: SEPARATE FEATURES AND TARGET
# ============================================================

# X contains independent features used for prediction.
# y contains the target column that we want to predict.

x = df.drop('Churn', axis=1)

# Convert target labels into numerical values:
# No  = 0 (Customer stays)
# Yes = 1 (Customer leaves)

y = df['Churn'].map({'No': 0, 'Yes': 1})


# ============================================================
# STEP 4: IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

# Numerical columns contain numeric values.
# Categorical columns contain text or category values.

num_cols = x.select_dtypes(include=np.number).columns.tolist()

cat_cols = x.select_dtypes(include='object').columns.tolist()


# ============================================================
# STEP 5: SPLIT DATASET INTO TRAINING AND TESTING SETS
# ============================================================

# 80% data is used for training.
# 20% data is used for testing.
# random_state=42 ensures reproducible results.
# stratify=y maintains the original target class distribution.

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# STEP 6: CREATE PREPROCESSING PIPELINES
# ============================================================

# Numerical Pipeline:
# 1. Fill missing values using the median.
# 2. Standardize numerical features using StandardScaler.

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Categorical Pipeline:
# 1. Fill missing values using the most frequent value.
# 2. Convert categorical values into numerical format using OneHotEncoder.
# handle_unknown='ignore' handles unseen categories in test data.

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown='ignore'))
])


# Combine numerical and categorical preprocessing.
# ColumnTransformer applies the appropriate pipeline
# to the corresponding columns.

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
], sparse_threshold=0)


# ============================================================
# STEP 7: DEFINE MACHINE LEARNING MODELS
# ============================================================

# We will compare three classification algorithms:
# 1. Logistic Regression
# 2. Support Vector Machine (SVM)
# 3. Random Forest

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "SVM": SVC(probability=True),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# ============================================================
# STEP 8: TRAIN MODELS WITH AND WITHOUT PCA
# ============================================================

# PCA (Principal Component Analysis) is a dimensionality
# reduction technique.
#
# n_components=0.95 means PCA retains enough components
# to explain at least 95% of the variance.
#
# We compare each model:
# True  = With PCA
# False = Without PCA

results = []
trained_models = {}

for name, model in models.items():

    for use_pca in [True, False]:

        steps = [("preprocessor", preprocessor)]

        # Apply PCA only when use_pca is True.
        if use_pca:
            steps.append(("pca", PCA(n_components=0.95)))

        # Add the classification model.
        steps.append(("model", model))

        # Create a complete machine learning pipeline.
        pipe = Pipeline(steps)

        # Train the pipeline.
        pipe.fit(x_train, y_train)

        # Predict target classes.
        y_pred = pipe.predict(x_test)

        # Predict probabilities for ROC-AUC calculation.
        y_prob = pipe.predict_proba(x_test)[:, 1]

        # Calculate evaluation metrics.
        results.append({
            "Model": name,
            "PCA": use_pca,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "ROC AUC": roc_auc_score(y_test, y_prob)
        })

        # Store trained models for future use.
        trained_models[(name, use_pca)] = pipe


# ============================================================
# STEP 9: COMPARE MODEL PERFORMANCE
# ============================================================

# Convert results into a DataFrame for easy comparison.

results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.round(3))


# ============================================================
# STEP 10: UNDERSTAND PCA RESULTS
# ============================================================

# Select Logistic Regression trained with PCA.
pca_model = trained_models[("Logistic Regression", True)]

# Access the PCA step from the pipeline.
pca = pca_model.named_steps["pca"]

# Display the number of selected principal components.
print("\nNumber of PCA Components:", pca.n_components_)

# Display the total explained variance.
print("Explained Variance:", pca.explained_variance_ratio_.sum())


# ============================================================
# STEP 11: CREATE FINAL PIPELINE
# ============================================================

# We use Logistic Regression with PCA for hyperparameter tuning.
#
# The complete pipeline ensures preprocessing and PCA
# are fitted separately within each cross-validation fold.

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("pca", PCA(n_components=0.95)),
    ("model", LogisticRegression(max_iter=2000))
])


# ============================================================
# STEP 12: HYPERPARAMETER TUNING USING GRIDSEARCHCV
# ============================================================

# C controls the regularization strength of Logistic Regression.
# Solver specifies the optimization algorithm.
#
# GridSearchCV tests different combinations of parameters
# using 5-fold cross-validation.
#
# scoring='f1' selects the model based on F1 score.

params = {
    'model__C': [0.01, 0.1, 1, 10, 100],
    'model__solver': ['liblinear', 'lbfgs']
}

grid = GridSearchCV(
    final_pipeline,
    params,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

# Train and tune the model.
grid.fit(x_train, y_train)

# Get the best-performing pipeline.
best_model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)


# ============================================================
# STEP 13: EVALUATE THE FINAL MODEL
# ============================================================

# Predict customer churn on unseen test data.
y_pre = grid.predict(x_test)

# Get predicted probabilities for the positive class.
y_prob = grid.predict_proba(x_test)[:, 1]

# Calculate final evaluation metrics.
final_results = {
    "Accuracy": accuracy_score(y_test, y_pre),
    "Precision": precision_score(y_test, y_pre),
    "Recall": recall_score(y_test, y_pre),
    "F1 Score": f1_score(y_test, y_pre),
    "ROC AUC": roc_auc_score(y_test, y_prob)
}

print("\nFinal Model Results:")
print(final_results)

# Display detailed classification performance.
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pre,
    target_names=["Not Churn", "Churn"]
))


# ============================================================
# STEP 14: VISUALIZE CONFUSION MATRIX
# ============================================================

# Confusion Matrix shows:
# True Negative  = Correctly predicted Not Churn.
# False Positive = Predicted Churn, but customer did not leave.
# False Negative = Predicted Not Churn, but customer left.
# True Positive  = Correctly predicted Churn.

cm = confusion_matrix(y_test, y_pre)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Churn", "Churn"],
    yticklabels=["Not Churn", "Churn"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Customer Churn Confusion Matrix")
plt.tight_layout()
plt.show()


# ============================================================
# STEP 15: SAVE AND LOAD THE TRAINED MODEL
# ============================================================

# Save the complete trained pipeline.
# It includes preprocessing, PCA and Logistic Regression.

joblib.dump(best_model, "customer_churn_model.pkl")

print("\nModel saved successfully!")

# Load the saved model.
loaded_model = joblib.load("customer_churn_model.pkl")

print("\nLoaded Model:")
print(loaded_model)




# ============================================================
# STEP 16: PREDICT CUSTOMER CHURN USING USER INPUT
# ============================================================

print("\nEnter Customer Details:")

age = int(input("Enter Age: "))
tenure = int(input("Enter Tenure Months: "))
monthly_charges = float(input("Enter Monthly Charges: "))
internet_usage = float(input("Enter Internet Usage (GB): "))
support_calls = int(input("Enter Support Calls: "))

contract_type = input("Enter Contract Type (Month-to-month / One year / Two year): ")
payment_method = input("Enter Payment Method (Credit card / Mailed check / Electronic check / Bank transfer): ")
internet_service = input("Enter Internet Service (No / DSL / Fiber optic): ")
auto_pay = input("Auto Pay (Yes / No): ")

customer_data = {
    "Age": age,
    "Tenure_Months": tenure,
    "Monthly_Charges": monthly_charges,
    "Internet_Usage_GB": internet_usage,
    "Support_Calls": support_calls,
    "Contract_Type": contract_type,
    "Payment_Method": payment_method,
    "Internet_Service": internet_service,
    "Auto_Pay": auto_pay
}

customer_df = pd.DataFrame([customer_data])

prediction = loaded_model.predict(customer_df)
probability = loaded_model.predict_proba(customer_df)[0][1]

print("\nCustomer Churn Prediction:")

if prediction[0] == 1:
    print("Customer is likely to Churn.")
else:
    print("Customer is likely to Stay.")

print("Churn Probability:", round(probability * 100, 2), "%")
print("Stay Probability:", round((1 - probability) * 100, 2), "%")



# ============================================================
# PROJECT COMPLETED
# ============================================================
