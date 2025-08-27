import joblib
import pandas as pd
import os

# This makes sure that the script can find other modules in the 'src' folder
# and that paths are relative to the project root, not the current working directory.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

from src.feature_extractor import extract_features

def predict_algo(file_path):
    """
    Predicts the best sorting algorithm for a given data file.
    
    Args:
        file_path (str): The absolute path to the data file.
        
    Returns:
        str: The name of the predicted algorithm.
    """
    # ✅ Load model using an absolute path
    model_path = os.path.join(project_root, "models", "model.pkl")
    model = joblib.load(model_path)

    # ✅ Extract features from the provided file path
    # The feature extractor returns [size, unique_ratio, sortedness]
    features = extract_features(file_path)

    # ✅ Create DataFrame from features with correct column names
    # The model was trained on columns: ['size', 'unique_ratio', 'sortedness']
    X = pd.DataFrame([features], columns=['size', 'unique_ratio', 'sortedness'])

    return model.predict(X)[0]
