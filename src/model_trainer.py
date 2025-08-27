import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
import joblib
import os
from imblearn.over_sampling import SMOTE # Import SMOTE

# --- Path Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
data_path = os.path.join(project_root, "data")
models_path = os.path.join(project_root, "models")
os.makedirs(models_path, exist_ok=True)

# --- Data Loading ---
print("Loading data...")
X = pd.read_csv(os.path.join(data_path, "X.csv"))
y = pd.read_csv(os.path.join(data_path, "y.csv")).squeeze()

# --- Model Training ---
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Apply SMOTE ---
print("\nOriginal training set distribution:")
print(y_train.value_counts())

smote = SMOTE(random_state=42, k_neighbors=min(2, len(y_train[y_train=='insertion'])-1)) # k_neighbors must be < samples in minority class
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("\nResampled training set distribution (after SMOTE):")
print(y_train_resampled.value_counts())

# --- THE IMPROVEMENT: Hyperparameter Tuning with GridSearchCV ---
print("\nStarting hyperparameter tuning with GridSearchCV...")

# Define the parameter grid to search
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# Create a base model
rf = RandomForestClassifier(random_state=42, n_jobs=-1)

# Instantiate the grid search model
# cv=3 means 3-fold cross-validation
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, 
                           cv=3, n_jobs=-1, verbose=2, scoring='f1_weighted')

# Fit the grid search to the data
grid_search.fit(X_train_resampled, y_train_resampled)

print("\nBest parameters found by GridSearchCV:")
print(grid_search.best_params_)

# Get the best model from the grid search
best_clf = grid_search.best_estimator_

# --- Evaluation ---
print("\nEvaluating best model on the original (unseen) test set...")
y_pred = best_clf.predict(X_test)
print("\n--- Classification Report (Tuned SMOTE Model) ---")
print(classification_report(y_test, y_pred))
print("-------------------------------------------------\n")

# --- Model Saving ---
model_save_path = os.path.join(models_path, "model.pkl")
print(f"Saving best model to {model_save_path}")
joblib.dump(best_clf, model_save_path)

print("Model training complete and final tuned model saved!")
