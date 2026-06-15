import joblib
import pandas as pd
import numpy as np
import json
import os

# Set paths relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'encoder.pkl')
EXPLAINER_PATH = os.path.join(BASE_DIR, 'explainer.pkl')
CONFIG_PATH = os.path.join(BASE_DIR, 'config.json')

# Load models
model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)
explainer = joblib.load(EXPLAINER_PATH)

with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

def predict_single(passenger_data: dict):
    """
    Accepts passenger_data dict with:
    - Pclass: int (1, 2, 3)
    - Name: str (contains title, e.g., 'Smith, Mr. John')
    - Sex: str ('male', 'female')
    - Age: float (optional)
    - SibSp: int
    - Parch: int
    - Fare: float (optional)
    - Embarked: str ('C', 'Q', 'S')
    - Cabin: str (optional)
    """
    # Create DataFrame
    df = pd.DataFrame([passenger_data])
    
    # 1. Feature Engineering
    # Title extraction
    if 'Name' in df.columns and pd.notna(df['Name'].iloc[0]):
        try:
            title = df['Name'].iloc[0].split(',')[1].split('.')[0].strip()
        except Exception:
            title = 'Mr'
    else:
        title = 'Mr'
        
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Officer', 'Rev': 'Officer', 'Col': 'Officer', 'Major': 'Officer',
        'Mlle': 'Miss', 'Mme': 'Mrs', 'Ms': 'Miss', 'Lady': 'Royalty',
        'the Countess': 'Royalty', 'Sir': 'Royalty', 'Don': 'Royalty',
        'Jonkheer': 'Royalty', 'Capt': 'Officer', 'Dona': 'Royalty'
    }
    df['Title'] = title_mapping.get(title, 'Other')
    
    # Family Size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Cabin Presence
    df['HasCabin'] = 1 if ('Cabin' in df.columns and pd.notna(df['Cabin'].iloc[0]) and df['Cabin'].iloc[0] != '') else 0
    
    # 2. Impute missing data
    pclass = int(df['Pclass'].iloc[0])
    title_key = f"{pclass}_{df['Title'].iloc[0]}"
    
    if 'Age' not in df.columns or pd.isna(df['Age'].iloc[0]) or df['Age'].iloc[0] is None:
        df['Age'] = config['age_medians'].get(title_key, config['global_age_median'])
    
    if 'Fare' not in df.columns or pd.isna(df['Fare'].iloc[0]) or df['Fare'].iloc[0] is None:
        df['Fare'] = config['fare_median']
        
    if 'Embarked' not in df.columns or pd.isna(df['Embarked'].iloc[0]) or df['Embarked'].iloc[0] is None:
        df['Embarked'] = config['embarked_mode']
        
    # Selected features
    features = ['Pclass', 'Sex', 'Age', 'FamilySize', 'Fare', 'Embarked', 'Title', 'HasCabin']
    X = df[features].copy()
    
    # Encode categorical columns
    categorical_cols = config['categorical_cols']
    numerical_cols = config['numerical_cols']
    
    X_encoded_cats = encoder.transform(X[categorical_cols])
    encoded_feature_names = config['encoded_feature_names']
    
    # Combine back
    X_processed = pd.DataFrame(
        np.hstack((X[numerical_cols].values, X_encoded_cats)),
        columns=numerical_cols + encoded_feature_names
    )
    
    # Predict
    prob = float(model.predict_proba(X_processed)[0, 1])
    survived = int(model.predict(X_processed)[0])
    
    # Explainability (SHAP values for single prediction)
    shap_values = explainer.shap_values(X_processed)
    
    # Handle SHAP 3D shape or list shape differences
    # shap_values[1] is the shap values for class 1 (survived)
    if isinstance(shap_values, list):
        # TreeExplainer might return list of arrays
        sv = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        # Array with dimensions (samples, features, classes)
        sv = shap_values[0, :, 1]
    else:
        # Standard 2D array (samples, features) for binary output
        sv = shap_values[0]
        
    # Zip feature names with SHAP values and original values
    explanation = []
    for col in X_processed.columns:
        val = X_processed[col].iloc[0]
        # Map back encoded column names to user readable strings
        explanation.append({
            "feature": col,
            "value": float(val),
            "shap_value": float(sv[X_processed.columns.get_loc(col)])
        })
        
    # Sort by absolute SHAP values to show top contributors
    explanation = sorted(explanation, key=lambda x: abs(x['shap_value']), reverse=True)
    
    # Base value
    base_val = float(explainer.expected_value[1]) if isinstance(explainer.expected_value, (list, np.ndarray)) else float(explainer.expected_value)
    
    return {
        "survived": survived,
        "probability": prob,
        "base_value": base_val,
        "explanation": explanation
    }

if __name__ == '__main__':
    # Test inference
    test_passenger = {
        "Pclass": 3,
        "Name": "Braund, Mr. Owen Harris",
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S",
        "Cabin": None
    }
    res = predict_single(test_passenger)
    print("Test Prediction Response:", json.dumps(res, indent=2))
