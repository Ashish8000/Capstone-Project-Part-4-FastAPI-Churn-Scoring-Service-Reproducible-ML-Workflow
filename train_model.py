import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

def train_and_evaluate():
    print("Starting Model Training Pipeline...")
    
    # 1. Check data availability
    data_path = "data/rfm_modeling_snapshot.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing modeling dataset: {data_path}. Please place the dataset package in data/ directory.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded dataset snapshot with shape: {df.shape}")
    
    # 2. Impute missing loyalty tier values with 'None'
    df['loyalty_tier'] = df['loyalty_tier'].fillna('None')
    
    # 3. Separate features and target
    cat_cols = ['city_tier', 'age_group', 'acquisition_channel', 'loyalty_tier', 'preferred_category', 'marketing_consent']
    num_cols = [
        'recency_days', 'frequency_180d', 'monetary_180d', 'return_rate_180d',
        'avg_discount_pct_180d', 'avg_rating_180d', 'category_diversity_180d',
        'ticket_count_90d', 'negative_ticket_rate_90d', 'avg_resolution_hours_90d',
        'days_since_signup', 'sessions_30d', 'product_views_30d', 'cart_adds_30d',
        'wishlist_adds_30d', 'abandoned_carts_30d', 'email_opens_30d',
        'campaign_clicks_30d', 'last_visit_days_ago'
    ]
    
    X = df[cat_cols + num_cols]
    y = df['churn_next_60d']
    splits = df['split']
    
    # 4. Split data
    X_train, y_train = X[splits == 'train'], y[splits == 'train']
    X_test, y_test = X[splits == 'test'], y[splits == 'test']
    
    print(f"Train split size: {X_train.shape[0]} samples")
    print(f"Test split size: {X_test.shape[0]} samples")
    
    # 5. Define preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols),
            ('num', StandardScaler(), num_cols)
        ]
    )
    
    # 6. Set up Gradient Boosting pipeline with optimal hyperparameters
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            min_samples_leaf=1,
            n_estimators=100,
            random_state=42
        ))
    ])
    
    # 7. Train the pipeline
    print("Fitting model...")
    model_pipeline.fit(X_train, y_train)
    
    # 8. Evaluate on test set using the optimal threshold
    # From model analysis, the business-optimal threshold is 0.19
    optimal_threshold = 0.19
    test_probs = model_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= optimal_threshold).astype(int)
    
    acc = accuracy_score(y_test, test_preds)
    prec = precision_score(y_test, test_preds)
    rec = recall_score(y_test, test_preds)
    f1 = f1_score(y_test, test_preds)
    roc_auc = roc_auc_score(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
    
    print("\n--- Test Evaluation Metrics ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    # 9. Save artifacts
    joblib.dump(model_pipeline, "model.pkl")
    print("\nSerialized model pipeline to model.pkl")
    
    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "selected_threshold": float(optimal_threshold)
    }
    
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Saved evaluation metrics to metrics.json")
    
    print("\nModel pipeline training successfully completed.")

if __name__ == "__main__":
    train_and_evaluate()
