import os
import json
import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

def preprocess_and_train():
    # Load dataset
    df = pd.read_csv('../titanic.csv')
    
    # 1. Feature Engineering
    # Extract Title
    df['Title'] = df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
    # Group rare titles
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Officer', 'Rev': 'Officer', 'Col': 'Officer', 'Major': 'Officer',
        'Mlle': 'Miss', 'Mme': 'Mrs', 'Ms': 'Miss', 'Lady': 'Royalty',
        'the Countess': 'Royalty', 'Sir': 'Royalty', 'Don': 'Royalty',
        'Jonkheer': 'Royalty', 'Capt': 'Officer', 'Dona': 'Royalty'
    }
    df['Title'] = df['Title'].map(title_mapping).fillna('Other')
    
    # Family Size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Cabin Presence
    df['HasCabin'] = df['Cabin'].notna().astype(int)
    
    # 2. Missing data imputation
    # Impute Embarked with Mode
    embarked_mode = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)
    
    # Impute Age with median based on Pclass and Title
    age_medians = df.groupby(['Pclass', 'Title'])['Age'].median().to_dict()
    def impute_age(row):
        if pd.isna(row['Age']):
            return age_medians.get((row['Pclass'], row['Title']), df['Age'].median())
        return row['Age']
    df['Age'] = df.apply(impute_age, axis=1)
    
    # Impute Fare with median
    fare_median = df['Fare'].median()
    df['Fare'] = df['Fare'].fillna(fare_median)
    
    # Selected features
    features = ['Pclass', 'Sex', 'Age', 'FamilySize', 'Fare', 'Embarked', 'Title', 'HasCabin']
    X = df[features].copy()
    y = df['Survived'].copy()
    
    # Categorical columns to encode
    categorical_cols = ['Sex', 'Embarked', 'Title']
    numerical_cols = ['Pclass', 'Age', 'FamilySize', 'Fare', 'HasCabin']
    
    # Fit OneHotEncoder
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_encoded_cats = encoder.fit_transform(X[categorical_cols])
    encoded_feature_names = encoder.get_feature_names_out(categorical_cols).tolist()
    
    # Combine back
    X_processed = pd.DataFrame(
        np.hstack((X[numerical_cols].values, X_encoded_cats)),
        columns=numerical_cols + encoded_feature_names
    )
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba))
    }
    print("Metrics:", metrics)
    
    # Save training metadata
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Fit SHAP explainer
    explainer = shap.TreeExplainer(model)
    
    # Global feature importances
    importances = model.feature_importances_
    feat_importance_dict = dict(zip(X_processed.columns, importances.tolist()))
    # Sort
    feat_importance_sorted = sorted(feat_importance_dict.items(), key=lambda x: x[1], reverse=True)
    with open('feature_importances.json', 'w') as f:
        json.dump(feat_importance_sorted, f, indent=4)
        
    # Save model and preprocessor objects
    joblib.dump(model, 'model.pkl')
    joblib.dump(encoder, 'encoder.pkl')
    joblib.dump(explainer, 'explainer.pkl')
    
    # Save categorical & numerical configurations for predictions
    config = {
        "features": features,
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
        "encoded_feature_names": encoded_feature_names,
        "age_medians": {f"{k[0]}_{k[1]}": float(v) for k, v in age_medians.items() if not pd.isna(v)},
        "global_age_median": float(df['Age'].median()),
        "fare_median": float(fare_median),
        "embarked_mode": str(embarked_mode)
    }
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=4)
        
    print("Artifacts successfully saved to model/ directory!")

if __name__ == '__main__':
    preprocess_and_train()
