import os
import json
import joblib
import pandas as pd
import numpy as np
from typing import List, Optional, Literal
from fastapi import FastAPI, HTTPException, status, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

# Define FastAPI application
app = FastAPI(
    title="D2C Churn Scoring API",
    description="Production scoring service for customer churn forecasting (60-day outlook).",
    version="1.0.0"
)

# Load serialized model
MODEL_PATH = "model.pkl"
pipeline = None

try:
    if os.path.exists(MODEL_PATH):
        pipeline = joblib.load(MODEL_PATH)
        print("Successfully loaded model.pkl")
    else:
        print("WARNING: model.pkl not found. API running without model. Please run train_model.py.")
except Exception as e:
    print(f"ERROR: Failed to load model.pkl: {e}")


# Define Pydantic models for input validation
class CustomerInput(BaseModel):
    # Categorical Features
    city_tier: Literal["Tier 1", "Tier 2", "Tier 3"] = Field(
        default="Tier 1", description="City classification tier"
    )
    age_group: Literal["18-24", "25-34", "35-44", "45+"] = Field(
        default="25-34", description="Age bracket of the customer"
    )
    acquisition_channel: Literal["Instagram", "Google Search", "Marketplace", "Referral", "Organic", "Influencer"] = Field(
        default="Instagram", description="Acquisition marketing channel"
    )
    loyalty_tier: Optional[Literal["Silver", "Gold", "Platinum", "None"]] = Field(
        default="None", description="Loyalty program tier. Nulls will be treated as 'None'."
    )
    preferred_category: Literal["Skin Care", "Hair Care", "Baby Care", "Makeup", "Wellness", "Fragrance"] = Field(
        default="Skin Care", description="Most purchased category"
    )
    marketing_consent: Literal["Yes", "No"] = Field(
        default="Yes", description="Has the customer consented to marketing communications?"
    )
    
    # RFM Metrics (180d window)
    recency_days: int = Field(
        default=15, ge=0, description="Number of days since last purchase"
    )
    frequency_180d: int = Field(
        default=2, ge=0, description="Number of distinct orders in the last 180 days"
    )
    monetary_180d: float = Field(
        default=1250.50, ge=0.0, description="Total monetary spend in the last 180 days"
    )
    return_rate_180d: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Fraction of orders containing returns"
    )
    avg_discount_pct_180d: float = Field(
        default=0.10, ge=0.0, le=1.0, description="Average discount rate applied on orders"
    )
    avg_rating_180d: float = Field(
        default=4.5, ge=0.0, le=5.0, description="Average review rating left by customer"
    )
    category_diversity_180d: int = Field(
        default=2, ge=0, description="Number of distinct categories purchased"
    )
    
    # Customer Service Metrics (90d window)
    ticket_count_90d: int = Field(
        default=0, ge=0, description="Total support tickets raised in the last 90 days"
    )
    negative_ticket_rate_90d: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Fraction of tickets with negative sentiment"
    )
    avg_resolution_hours_90d: float = Field(
        default=0.0, ge=0.0, description="Average support ticket resolution time in hours"
    )
    
    # Acquisition Profile
    days_since_signup: int = Field(
        default=120, ge=0, description="Tenure in days since signing up"
    )
    
    # Web/App Activity (30d window)
    sessions_30d: int = Field(
        default=8, ge=0, description="Total active browsing sessions in the last 30 days"
    )
    product_views_30d: int = Field(
        default=25, ge=0, description="Total detail page product views"
    )
    cart_adds_30d: int = Field(
        default=3, ge=0, description="Number of times item was added to cart"
    )
    wishlist_adds_30d: int = Field(
        default=2, ge=0, description="Number of times item was added to wishlist"
    )
    abandoned_carts_30d: int = Field(
        default=1, ge=0, description="Number of carts abandoned in the checkout pipeline"
    )
    email_opens_30d: int = Field(
        default=5, ge=0, description="Number of marketing emails opened"
    )
    campaign_clicks_30d: int = Field(
        default=1, ge=0, description="Number of clicks on campaign links"
    )
    last_visit_days_ago: int = Field(
        default=4, ge=0, description="Days since last website/app action"
    )

    # Convert null to 'None' for loyalty_tier
    @field_validator('loyalty_tier', mode='before')
    @classmethod
    def handle_null_loyalty_tier(cls, v):
        if v is None or (isinstance(v, str) and v.lower() in ("null", "none", "nan", "")):
            return "None"
        return v


# Define Output Model
class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., description="Estimated probability of churning in next 60 days")
    predicted_class: int = Field(..., description="Binary class: 1 (churn), 0 (active) using threshold 0.19")
    risk_level: str = Field(..., description="Qualitative risk classification: low, medium, high")
    risk_explanation: str = Field(..., description="Actionable explanation of churn risk drivers")


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]


# Threshold config
OPTIMAL_THRESHOLD = 0.19


def explain_prediction(features: CustomerInput, prob: float) -> str:
    """
    Generates a human-readable, highly contextual risk explanation based on customer features.
    """
    reasons = []
    
    if prob >= OPTIMAL_THRESHOLD:
        # Highlight negative drivers (reasons for churn)
        if features.recency_days >= 45:
            reasons.append(f"no purchase activity in {features.recency_days} days")
        if features.last_visit_days_ago >= 15:
            reasons.append(f"no app/web interactions in the last {features.last_visit_days_ago} days")
        if features.sessions_30d <= 2:
            reasons.append("extremely low browsing engagement (<=2 sessions in 30 days)")
        if features.ticket_count_90d >= 2 and features.negative_ticket_rate_90d > 0.4:
            reasons.append(f"elevated complaints ({features.ticket_count_90d} support tickets with {features.negative_ticket_rate_90d:.0%} negative sentiment)")
        if features.avg_rating_180d > 0 and features.avg_rating_180d <= 2.5:
            reasons.append(f"poor satisfaction ratings (average product rating of {features.avg_rating_180d:.1f}/5.0)")
        if features.days_since_signup <= 60:
            reasons.append(f"volatile newly-acquired profile ({features.days_since_signup} days since signup)")
        if features.abandoned_carts_30d >= 2:
            reasons.append(f"unresolved purchase intent indicated by {features.abandoned_carts_30d} abandoned carts")
        if features.frequency_180d == 1:
            reasons.append("single-purchase customer profile with lack of repeat behavior")
        if features.avg_discount_pct_180d >= 0.35:
            reasons.append(f"heavy discount dependence (average discount of {features.avg_discount_pct_180d:.0%})")
            
        if not reasons:
            reasons.append("a combination of low session engagement and transactional recency")
            
        lead_text = "Elevated churn risk is driven by: "
        if len(reasons) == 1:
            return lead_text + reasons[0] + "."
        elif len(reasons) == 2:
            return lead_text + f"{reasons[0]} and {reasons[1]}."
        else:
            return lead_text + f"{', '.join(reasons[:-1])}, and {reasons[-1]}."
            
    else:
        # Highlight positive drivers (reasons for staying active)
        if features.recency_days <= 14:
            reasons.append(f"recent transaction ({features.recency_days} days ago)")
        if features.sessions_30d >= 10:
            reasons.append(f"strong app activity ({features.sessions_30d} sessions in 30 days)")
        if features.frequency_180d >= 4:
            reasons.append(f"frequent repeat orders ({features.frequency_180d} in 180 days)")
        if features.loyalty_tier in ["Gold", "Platinum"]:
            reasons.append(f"premium loyalty status ({features.loyalty_tier} member)")
        if features.days_since_signup >= 180:
            reasons.append(f"high customer longevity ({features.days_since_signup} days since signup)")
        if features.ticket_count_90d == 0:
            reasons.append("zero customer support incidents reported")
        if features.avg_rating_180d >= 4.0:
            reasons.append(f"high product ratings (average rating: {features.avg_rating_180d:.1f}/5.0)")
            
        if not reasons:
            reasons.append("a stable baseline of purchase activity and app engagement")
            
        lead_text = "Stable retention risk is supported by: "
        if len(reasons) == 1:
            return lead_text + reasons[0] + "."
        elif len(reasons) == 2:
            return lead_text + f"{reasons[0]} and {reasons[1]}."
        else:
            return lead_text + f"{', '.join(reasons[:-1])}, and {reasons[-1]}."


# HEALTH ENDPOINT
@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """
    Verifies API status, model loading, and threshold configuration.
    """
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
        "model_version": "1.0.0",
        "selected_threshold": OPTIMAL_THRESHOLD
    }


# PREDICT SINGLE
@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_churn(payload: CustomerInput):
    """
    Scores a single customer payload and returns probability, predicted class, risk level, and explanation.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Scoring model pipeline is not loaded. Please run train_model.py."
        )
    
    try:
        # Construct DataFrame mapping inputs directly to trained pipeline features
        df_input = pd.DataFrame([payload.model_dump()])
        
        # Run prediction pipeline
        prob = float(pipeline.predict_proba(df_input)[0, 1])
        pred_class = int(prob >= OPTIMAL_THRESHOLD)
        
        # Risk level categorization
        if prob < 0.10:
            risk_lvl = "low"
        elif prob < OPTIMAL_THRESHOLD:
            risk_lvl = "medium"
        else:
            risk_lvl = "high"
            
        explanation = explain_prediction(payload, prob)
        
        return PredictionResponse(
            churn_probability=round(prob, 4),
            predicted_class=pred_class,
            risk_level=risk_lvl,
            risk_explanation=explanation
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring engine error: {str(e)}"
        )


# BATCH PREDICT
@app.post("/batch_predict", response_model=BatchResponse, status_code=status.HTTP_200_OK)
def predict_churn_batch(payloads: List[CustomerInput]):
    """
    Accepts an array of customer payloads and returns churn scores, classifications, and explanations.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Scoring model pipeline is not loaded. Please run train_model.py."
        )
        
    if not payloads:
        return BatchResponse(predictions=[])
        
    try:
        # Load batch into DataFrame
        df_input = pd.DataFrame([p.model_dump() for p in payloads])
        
        # Execute pipeline
        probs = pipeline.predict_proba(df_input)[:, 1]
        
        predictions = []
        for i, prob in enumerate(probs):
            prob_val = float(prob)
            pred_class = int(prob_val >= OPTIMAL_THRESHOLD)
            
            if prob_val < 0.10:
                risk_lvl = "low"
            elif prob_val < OPTIMAL_THRESHOLD:
                risk_lvl = "medium"
            else:
                risk_lvl = "high"
                
            explanation = explain_prediction(payloads[i], prob_val)
            
            predictions.append(
                PredictionResponse(
                    churn_probability=round(prob_val, 4),
                    predicted_class=pred_class,
                    risk_level=risk_lvl,
                    risk_explanation=explanation
                )
            )
            
        return BatchResponse(predictions=predictions)
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring engine batch error: {str(e)}"
        )


# PRESET HTML DASHBOARD ROUTE
@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """
    Serves a beautifully crafted, state-of-the-art interactive CRM scoring dashboard.
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ChurnRisk AI - Customer Scoring Portal</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-gradient: linear-gradient(135deg, #0b0f19 0%, #111827 100%);
                --panel-bg: rgba(22, 30, 49, 0.7);
                --border-color: rgba(255, 255, 255, 0.08);
                --primary: #3b82f6;
                --primary-glow: rgba(59, 130, 246, 0.4);
                --success: #10b981;
                --success-glow: rgba(16, 185, 129, 0.2);
                --warning: #f59e0b;
                --danger: #ef4444;
                --danger-glow: rgba(239, 68, 68, 0.3);
                --text-main: #f3f4f6;
                --text-muted: #9ca3af;
                --glass-shim: rgba(255, 255, 255, 0.03);
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                font-family: 'Outfit', sans-serif;
                background: var(--bg-gradient);
                color: var(--text-main);
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                justify-content: flex-start;
                align-items: center;
                overflow-x: hidden;
                padding: 2rem 1rem;
            }

            header {
                width: 100%;
                max-width: 1200px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 2rem;
                padding: 0 1rem;
            }

            .logo {
                font-size: 1.8rem;
                font-weight: 700;
                background: linear-gradient(90deg, #60a5fa, #3b82f6, #2563eb);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }

            .logo-dot {
                width: 10px;
                height: 10px;
                background-color: var(--primary);
                border-radius: 50%;
                display: inline-block;
                box-shadow: 0 0 12px var(--primary-glow);
            }

            .status-badge {
                background: rgba(16, 185, 129, 0.1);
                border: 1px solid var(--success);
                color: var(--success);
                padding: 0.4rem 1rem;
                border-radius: 20px;
                font-size: 0.85rem;
                font-weight: 500;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }

            .status-pulse {
                width: 8px;
                height: 8px;
                background-color: var(--success);
                border-radius: 50%;
                animation: pulse 1.5s infinite;
            }

            @keyframes pulse {
                0% { transform: scale(0.9); opacity: 0.6; }
                50% { transform: scale(1.2); opacity: 1; box-shadow: 0 0 8px var(--success-glow); }
                100% { transform: scale(0.9); opacity: 0.6; }
            }

            .main-container {
                width: 100%;
                max-width: 1200px;
                display: grid;
                grid-template-columns: 1.4fr 1fr;
                gap: 2rem;
                padding: 0 1rem;
            }

            @media (max-width: 992px) {
                .main-container {
                    grid-template-columns: 1fr;
                }
            }

            .card {
                background: var(--panel-bg);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid var(--border-color);
                border-radius: 16px;
                padding: 2rem;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
                position: relative;
                overflow: hidden;
            }

            .card::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 4px;
                background: linear-gradient(90deg, var(--primary), transparent);
            }

            h2 {
                font-size: 1.4rem;
                font-weight: 600;
                margin-bottom: 1.5rem;
                color: var(--text-main);
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }

            .tabs {
                display: flex;
                gap: 0.5rem;
                margin-bottom: 1.5rem;
                background: rgba(0, 0, 0, 0.2);
                padding: 0.3rem;
                border-radius: 8px;
                border: 1px solid var(--border-color);
            }

            .tab-btn {
                flex: 1;
                background: transparent;
                border: none;
                color: var(--text-muted);
                padding: 0.6rem;
                border-radius: 6px;
                cursor: pointer;
                font-size: 0.9rem;
                font-weight: 500;
                transition: all 0.3s ease;
            }

            .tab-btn.active {
                background: var(--primary);
                color: white;
                box-shadow: 0 4px 12px var(--primary-glow);
            }

            .form-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 1.2rem;
            }

            @media (max-width: 576px) {
                .form-grid {
                    grid-template-columns: 1fr;
                }
            }

            .form-group {
                display: flex;
                flex-direction: column;
                gap: 0.4rem;
            }

            .form-group.full-width {
                grid-column: 1 / -1;
            }

            label {
                font-size: 0.85rem;
                color: var(--text-muted);
                font-weight: 500;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            input, select {
                background: rgba(0, 0, 0, 0.3);
                border: 1px solid var(--border-color);
                border-radius: 8px;
                padding: 0.75rem 1rem;
                color: var(--text-main);
                font-family: inherit;
                font-size: 0.95rem;
                transition: all 0.3s ease;
                outline: none;
            }

            input:focus, select:focus {
                border-color: var(--primary);
                box-shadow: 0 0 0 3px var(--primary-glow);
                background: rgba(0, 0, 0, 0.4);
            }

            .btn-submit {
                grid-column: 1 / -1;
                background: linear-gradient(90deg, #3b82f6, #2563eb);
                color: white;
                border: none;
                padding: 0.9rem 1.5rem;
                border-radius: 8px;
                font-size: 1rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                justify-content: center;
                align-items: center;
                gap: 0.5rem;
                box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4);
                margin-top: 1rem;
            }

            .btn-submit:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(37, 99, 235, 0.5);
            }

            .btn-submit:active {
                transform: translateY(0);
            }

            .results-panel {
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
            }

            .output-card {
                background: rgba(0, 0, 0, 0.25);
                border: 1px solid var(--border-color);
                border-radius: 12px;
                padding: 1.5rem;
                display: flex;
                flex-direction: column;
                align-items: center;
                text-align: center;
                min-height: 250px;
                justify-content: center;
                position: relative;
            }

            .gauge-container {
                position: relative;
                width: 150px;
                height: 150px;
                margin-bottom: 1rem;
            }

            .gauge-svg {
                transform: rotate(-90deg);
                width: 100%;
                height: 100%;
            }

            .gauge-bg {
                fill: none;
                stroke: rgba(255, 255, 255, 0.05);
                stroke-width: 10;
            }

            .gauge-fill {
                fill: none;
                stroke: var(--primary);
                stroke-width: 10;
                stroke-dasharray: 440;
                stroke-dashoffset: 440;
                transition: stroke-dashoffset 1s ease-out, stroke 1s ease;
                stroke-linecap: round;
            }

            .gauge-text {
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                font-size: 1.8rem;
                font-weight: 700;
                color: var(--text-main);
            }

            .gauge-label {
                font-size: 0.75rem;
                color: var(--text-muted);
                text-transform: uppercase;
                margin-top: 2px;
            }

            .badge {
                padding: 0.4rem 1rem;
                border-radius: 20px;
                font-size: 0.9rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 1rem;
            }

            .badge-low {
                background: rgba(16, 185, 129, 0.1);
                color: var(--success);
                border: 1px solid rgba(16, 185, 129, 0.3);
            }

            .badge-medium {
                background: rgba(245, 158, 11, 0.1);
                color: var(--warning);
                border: 1px solid rgba(245, 158, 11, 0.3);
            }

            .badge-high {
                background: rgba(239, 68, 68, 0.1);
                color: var(--danger);
                border: 1px solid rgba(239, 68, 68, 0.3);
                box-shadow: 0 0 12px rgba(239, 68, 68, 0.1);
            }

            .explanation {
                font-size: 0.95rem;
                color: var(--text-main);
                line-height: 1.5;
                background: rgba(255, 255, 255, 0.02);
                border-left: 3px solid var(--primary);
                padding: 1rem;
                border-radius: 0 8px 8px 0;
                width: 100%;
                text-align: left;
            }

            .explanation.high {
                border-left-color: var(--danger);
            }

            .explanation.low {
                border-left-color: var(--success);
            }

            .placeholder-text {
                color: var(--text-muted);
                font-size: 0.95rem;
            }

            .info-item {
                display: flex;
                justify-content: space-between;
                border-bottom: 1px solid rgba(255, 255, 255, 0.05);
                padding: 0.75rem 0;
                font-size: 0.9rem;
            }

            .info-item:last-child {
                border-bottom: none;
            }

            .info-label {
                color: var(--text-muted);
            }

            .info-value {
                font-weight: 500;
            }

            /* Batch Section */
            .batch-section {
                display: none;
            }

            .dropzone {
                border: 2px dashed var(--border-color);
                border-radius: 12px;
                padding: 3rem 1.5rem;
                text-align: center;
                cursor: pointer;
                background: rgba(0, 0, 0, 0.15);
                transition: all 0.3s ease;
                margin-bottom: 1.5rem;
            }

            .dropzone:hover, .dropzone.dragover {
                border-color: var(--primary);
                background: rgba(59, 130, 246, 0.05);
            }

            .dropzone svg {
                width: 48px;
                height: 48px;
                stroke: var(--text-muted);
                margin-bottom: 1rem;
            }

            .dropzone.dragover svg {
                stroke: var(--primary);
            }

            .table-container {
                overflow-x: auto;
                margin-top: 1.5rem;
                border-radius: 8px;
                border: 1px solid var(--border-color);
            }

            table {
                width: 100%;
                border-collapse: collapse;
                text-align: left;
                font-size: 0.85rem;
            }

            th, td {
                padding: 0.75rem 1rem;
                border-bottom: 1px solid var(--border-color);
            }

            th {
                background: rgba(0, 0, 0, 0.3);
                color: var(--text-muted);
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            tr:last-child td {
                border-bottom: none;
            }

            .risk-indicator {
                width: 10px;
                height: 10px;
                border-radius: 50%;
                display: inline-block;
                margin-right: 0.5rem;
            }

            .risk-indicator.low { background-color: var(--success); }
            .risk-indicator.medium { background-color: var(--warning); }
            .risk-indicator.high { background-color: var(--danger); }

            /* Spinner */
            .spinner {
                border: 4px solid rgba(255, 255, 255, 0.1);
                width: 36px;
                height: 36px;
                border-radius: 50%;
                border-left-color: var(--primary);
                animation: spin 1s linear infinite;
                margin-bottom: 1rem;
            }

            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>

        <header>
            <div class="logo">
                <div class="logo-dot"></div>
                ChurnRisk AI
            </div>
            <div class="status-badge">
                <div class="status-pulse"></div>
                Scoring Engine Active
            </div>
        </header>

        <div class="main-container">
            <!-- INPUT COLUMN -->
            <div class="card">
                <h2>
                    <svg style="width:24px;height:24px;fill:currentColor" viewBox="0 0 24 24">
                        <path d="M19,3H5C3.89,3 3,3.89 3,5V19A2,2 0 0,0 5,21H19A2,2 0 0,0 21,19V5C21,3.89 20.1,3 19,3M19,5V19H5V5H19M7,7V9H17V7H7M7,11V13H17V11H7M7,15V17H14V15H7Z" />
                    </svg>
                    CRM Prediction Console
                </h2>

                <div class="tabs">
                    <button class="tab-btn active" onclick="switchTab('single')">Single Customer</button>
                    <button class="tab-btn" onclick="switchTab('batch')">Batch CSV Upload</button>
                </div>

                <!-- SINGLE CUSTOMER SECTION -->
                <div class="single-section" id="single-sec">
                    <form id="predict-form" class="form-grid" onsubmit="submitSingle(event)">
                        <!-- Categorical Features -->
                        <div class="form-group">
                            <label for="city_tier">City Tier</label>
                            <select id="city_tier" required>
                                <option value="Tier 1">Tier 1</option>
                                <option value="Tier 2">Tier 2</option>
                                <option value="Tier 3">Tier 3</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="age_group">Age Group</label>
                            <select id="age_group" required>
                                <option value="18-24">18-24</option>
                                <option value="25-34" selected>25-34</option>
                                <option value="35-44">35-44</option>
                                <option value="45+">45+</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="acquisition_channel">Acquisition Channel</label>
                            <select id="acquisition_channel" required>
                                <option value="Instagram" selected>Instagram</option>
                                <option value="Google Search">Google Search</option>
                                <option value="Marketplace">Marketplace</option>
                                <option value="Referral">Referral</option>
                                <option value="Organic">Organic</option>
                                <option value="Influencer">Influencer</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="loyalty_tier">Loyalty Program Tier</label>
                            <select id="loyalty_tier" required>
                                <option value="None" selected>None</option>
                                <option value="Silver">Silver</option>
                                <option value="Gold">Gold</option>
                                <option value="Platinum">Platinum</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="preferred_category">Preferred Category</label>
                            <select id="preferred_category" required>
                                <option value="Skin Care" selected>Skin Care</option>
                                <option value="Hair Care">Hair Care</option>
                                <option value="Baby Care">Baby Care</option>
                                <option value="Makeup">Makeup</option>
                                <option value="Wellness">Wellness</option>
                                <option value="Fragrance">Fragrance</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="marketing_consent">Marketing Consent</label>
                            <select id="marketing_consent" required>
                                <option value="Yes" selected>Yes</option>
                                <option value="No">No</option>
                            </select>
                        </div>

                        <!-- Numeric Features -->
                        <div class="form-group">
                            <label for="recency_days">Recency (Days)</label>
                            <input type="number" id="recency_days" value="15" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="frequency_180d">Frequency (180d Orders)</label>
                            <input type="number" id="frequency_180d" value="2" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="monetary_180d">Monetary Spend (180d)</label>
                            <input type="number" id="monetary_180d" value="1250.50" min="0" step="0.01" required>
                        </div>
                        <div class="form-group">
                            <label for="return_rate_180d">Return Rate (180d)</label>
                            <input type="number" id="return_rate_180d" value="0.0" min="0" max="1" step="0.01" required>
                        </div>
                        <div class="form-group">
                            <label for="avg_discount_pct_180d">Avg Discount Rate</label>
                            <input type="number" id="avg_discount_pct_180d" value="0.10" min="0" max="1" step="0.01" required>
                        </div>
                        <div class="form-group">
                            <label for="avg_rating_180d">Avg Rating (0-5)</label>
                            <input type="number" id="avg_rating_180d" value="4.5" min="0" max="5" step="0.1" required>
                        </div>
                        <div class="form-group">
                            <label for="category_diversity_180d">Category Diversity</label>
                            <input type="number" id="category_diversity_180d" value="2" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="days_since_signup">Tenure (Days since Signup)</label>
                            <input type="number" id="days_since_signup" value="120" min="0" required>
                        </div>

                        <!-- App interactions -->
                        <div class="form-group">
                            <label for="sessions_30d">Sessions (30d)</label>
                            <input type="number" id="sessions_30d" value="8" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="product_views_30d">Product Views (30d)</label>
                            <input type="number" id="product_views_30d" value="25" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="cart_adds_30d">Cart Adds (30d)</label>
                            <input type="number" id="cart_adds_30d" value="3" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="wishlist_adds_30d">Wishlist Adds (30d)</label>
                            <input type="number" id="wishlist_adds_30d" value="2" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="abandoned_carts_30d">Abandoned Carts (30d)</label>
                            <input type="number" id="abandoned_carts_30d" value="1" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="email_opens_30d">Email Opens (30d)</label>
                            <input type="number" id="email_opens_30d" value="5" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="campaign_clicks_30d">Campaign Clicks (30d)</label>
                            <input type="number" id="campaign_clicks_30d" value="1" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="last_visit_days_ago">Last Visit (Days Ago)</label>
                            <input type="number" id="last_visit_days_ago" value="4" min="0" required>
                        </div>

                        <!-- Service tickets -->
                        <div class="form-group">
                            <label for="ticket_count_90d">Support Tickets (90d)</label>
                            <input type="number" id="ticket_count_90d" value="0" min="0" required>
                        </div>
                        <div class="form-group">
                            <label for="negative_ticket_rate_90d">Negative Ticket Rate</label>
                            <input type="number" id="negative_ticket_rate_90d" value="0.0" min="0" max="1" step="0.01" required>
                        </div>
                        <div class="form-group">
                            <label for="avg_resolution_hours_90d">Avg Resolution Time (hrs)</label>
                            <input type="number" id="avg_resolution_hours_90d" value="0.0" min="0" step="0.1" required>
                        </div>

                        <button type="submit" class="btn-submit">
                            Score Customer Risk
                        </button>
                    </form>
                </div>

                <!-- BATCH SECTION -->
                <div class="batch-section" id="batch-sec">
                    <div class="dropzone" id="dropzone" onclick="document.getElementById('csv-file').click()" ondragover="dragOver(event)" ondragleave="dragLeave(event)" ondrop="handleDrop(event)">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                            <polyline points="17 8 12 3 7 8" />
                            <line x1="12" y1="3" x2="12" y2="15" />
                        </svg>
                        <p style="font-size:1.1rem;font-weight:500;margin-top:0.5rem">Drag and drop customer CSV file here</p>
                        <p style="color:var(--text-muted);font-size:0.85rem;margin-top:0.3rem">or click to browse local files</p>
                        <input type="file" id="csv-file" style="display:none" accept=".csv" onchange="handleFileSelect(event)">
                    </div>

                    <div id="batch-stats" style="display:none;margin-bottom:1.5rem">
                        <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:1rem">
                            <div style="background:rgba(0,0,0,0.2);padding:1rem;border-radius:8px;text-align:center">
                                <p style="font-size:0.8rem;color:var(--text-muted)">TOTAL SCORED</p>
                                <p id="stat-total" style="font-size:1.5rem;font-weight:700;margin-top:0.2rem">0</p>
                            </div>
                            <div style="background:rgba(239,68,68,0.1);padding:1rem;border-radius:8px;text-align:center;border:1px solid rgba(239,68,68,0.2)">
                                <p style="font-size:0.8rem;color:var(--danger)">HIGH RISK</p>
                                <p id="stat-high" style="font-size:1.5rem;font-weight:700;margin-top:0.2rem;color:var(--danger)">0</p>
                            </div>
                            <div style="background:rgba(16,185,129,0.1);padding:1rem;border-radius:8px;text-align:center;border:1px solid rgba(16,185,129,0.2)">
                                <p style="font-size:0.8rem;color:var(--success)">LOW RISK</p>
                                <p id="stat-low" style="font-size:1.5rem;font-weight:700;margin-top:0.2rem;color:var(--success)">0</p>
                            </div>
                        </div>
                    </div>

                    <div class="table-container" id="batch-table-container" style="display:none">
                        <table>
                            <thead>
                                <tr>
                                    <th>#</th>
                                    <th>Risk Level</th>
                                    <th>Probability</th>
                                    <th>Action Triggered</th>
                                    <th>Key Risk Explanation</th>
                                </tr>
                            </thead>
                            <tbody id="batch-table-body">
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <!-- RESULTS COLUMN -->
            <div class="results-panel">
                <div class="card" style="height:100%">
                    <h2>
                        <svg style="width:24px;height:24px;fill:currentColor" viewBox="0 0 24 24">
                            <path d="M11,9H13V7H11M12,20C7.59,20 4,16.41 4,12C4,7.59 7.59,4 12,4C16.41,4 20,7.59 20,12C20,16.41 16.41,20 12,20M12,2A10,10 0 0,0 2,12A10,10 0 0,0 12,22A10,10 0 0,0 22,12A10,10 0 0,0 12,2M11,17H13V11H11V17Z" />
                        </svg>
                        Scoring Output Insights
                    </h2>

                    <div id="results-display" class="output-card">
                        <div class="placeholder-text" id="result-placeholder">
                            Submit a customer profile or upload a CSV file to evaluate predictive risk.
                        </div>

                        <!-- SINGLE PREDICTION UI -->
                        <div id="single-result" style="display:none;width:100%;align-items:center;flex-direction:column">
                            <div class="gauge-container">
                                <svg class="gauge-svg" viewBox="0 0 160 160">
                                    <circle class="gauge-bg" cx="80" cy="80" r="70"></circle>
                                    <circle class="gauge-fill" id="gauge-arc" cx="80" cy="80" r="70"></circle>
                                </svg>
                                <div class="gauge-text" id="gauge-prob">0.00%</div>
                            </div>
                            <div class="gauge-label">Churn Risk Probability</div>
                            
                            <div class="badge" id="risk-badge">LOW</div>
                            
                            <div class="explanation" id="risk-exp">
                                Reasons
                            </div>

                            <div style="width:100%;margin-top:2rem">
                                <div class="info-item">
                                    <div class="info-label">Active Threshold</div>
                                    <div class="info-value">0.19</div>
                                </div>
                                <div class="info-item">
                                    <div class="info-label">CRM Action Standard</div>
                                    <div id="info-action" class="info-value">Standard Engagement</div>
                                </div>
                            </div>
                        </div>

                        <!-- LOADING SPINNER -->
                        <div id="loading" style="display:none;align-items:center;flex-direction:column">
                            <div class="spinner"></div>
                            <p style="color:var(--text-muted);font-size:0.9rem">Executing pipeline inference...</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            function switchTab(mode) {
                const tabs = document.querySelectorAll('.tab-btn');
                tabs[0].classList.toggle('active', mode === 'single');
                tabs[1].classList.toggle('active', mode === 'batch');
                
                document.getElementById('single-sec').style.display = mode === 'single' ? 'block' : 'none';
                document.getElementById('batch-sec').style.display = mode === 'batch' ? 'block' : 'none';
                
                // Clear displays
                document.getElementById('result-placeholder').style.display = 'block';
                document.getElementById('single-result').style.display = 'none';
                document.getElementById('batch-stats').style.display = 'none';
                document.getElementById('batch-table-container').style.display = 'none';
            }

            async function submitSingle(e) {
                e.preventDefault();
                
                document.getElementById('result-placeholder').style.display = 'none';
                document.getElementById('single-result').style.display = 'none';
                document.getElementById('loading').style.display = 'flex';

                const data = {
                    city_tier: document.getElementById('city_tier').value,
                    age_group: document.getElementById('age_group').value,
                    acquisition_channel: document.getElementById('acquisition_channel').value,
                    loyalty_tier: document.getElementById('loyalty_tier').value,
                    preferred_category: document.getElementById('preferred_category').value,
                    marketing_consent: document.getElementById('marketing_consent').value,
                    recency_days: parseInt(document.getElementById('recency_days').value),
                    frequency_180d: parseInt(document.getElementById('frequency_180d').value),
                    monetary_180d: parseFloat(document.getElementById('monetary_180d').value),
                    return_rate_180d: parseFloat(document.getElementById('return_rate_180d').value),
                    avg_discount_pct_180d: parseFloat(document.getElementById('avg_discount_pct_180d').value),
                    avg_rating_180d: parseFloat(document.getElementById('avg_rating_180d').value),
                    category_diversity_180d: parseInt(document.getElementById('category_diversity_180d').value),
                    days_since_signup: parseInt(document.getElementById('days_since_signup').value),
                    sessions_30d: parseInt(document.getElementById('sessions_30d').value),
                    product_views_30d: parseInt(document.getElementById('product_views_30d').value),
                    cart_adds_30d: parseInt(document.getElementById('cart_adds_30d').value),
                    wishlist_adds_30d: parseInt(document.getElementById('wishlist_adds_30d').value),
                    abandoned_carts_30d: parseInt(document.getElementById('abandoned_carts_30d').value),
                    email_opens_30d: parseInt(document.getElementById('email_opens_30d').value),
                    campaign_clicks_30d: parseInt(document.getElementById('campaign_clicks_30d').value),
                    last_visit_days_ago: parseInt(document.getElementById('last_visit_days_ago').value),
                    ticket_count_90d: parseInt(document.getElementById('ticket_count_90d').value),
                    negative_ticket_rate_90d: parseFloat(document.getElementById('negative_ticket_rate_90d').value),
                    avg_resolution_hours_90d: parseFloat(document.getElementById('avg_resolution_hours_90d').value)
                };

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify(data)
                    });
                    
                    if (!response.ok) {
                        const err = await response.json();
                        throw new Error(err.detail || 'Prediction request failed');
                    }
                    
                    const res = await response.json();
                    displaySingleResult(res);
                } catch (err) {
                    alert(err.message);
                    document.getElementById('result-placeholder').style.display = 'block';
                } finally {
                    document.getElementById('loading').style.display = 'none';
                }
            }

            function displaySingleResult(res) {
                const probPct = (res.churn_probability * 100).toFixed(1) + '%';
                document.getElementById('gauge-prob').innerText = probPct;
                
                // Draw arc
                const arc = document.getElementById('gauge-arc');
                const maxDash = 440; // 2 * pi * r (r=70)
                const offset = maxDash - (res.churn_probability * maxDash);
                arc.style.strokeDashoffset = offset;
                
                // Set gauge colors
                let colorClass = '#10b981'; // low
                let actionStr = 'Standard Engagement';
                if (res.risk_level === 'medium') {
                    colorClass = '#f59e0b';
                    actionStr = 'Enhanced CRM Monitoring';
                } else if (res.risk_level === 'high') {
                    colorClass = '#ef4444';
                    actionStr = 'TRIGGER INR 30 RETENTION CAMPAIGN';
                }
                
                arc.style.stroke = colorClass;
                
                const badge = document.getElementById('risk-badge');
                badge.className = 'badge badge-' + res.risk_level;
                badge.innerText = res.risk_level + ' Churn Risk';
                
                const expBox = document.getElementById('risk-exp');
                expBox.innerText = res.risk_explanation;
                expBox.className = 'explanation ' + res.risk_level;
                
                document.getElementById('info-action').innerText = actionStr;
                document.getElementById('info-action').style.color = colorClass;
                
                document.getElementById('single-result').style.display = 'flex';
            }

            function dragOver(e) {
                e.preventDefault();
                document.getElementById('dropzone').classList.add('dragover');
            }

            function dragLeave(e) {
                e.preventDefault();
                document.getElementById('dropzone').classList.remove('dragover');
            }

            function handleDrop(e) {
                e.preventDefault();
                document.getElementById('dropzone').classList.remove('dragover');
                const files = e.dataTransfer.files;
                if (files.length) {
                    processCSV(files[0]);
                }
            }

            function handleFileSelect(e) {
                const files = e.target.files;
                if (files.length) {
                    processCSV(files[0]);
                }
            }

            function processCSV(file) {
                const reader = new FileReader();
                reader.onload = async function(e) {
                    const text = e.target.result;
                    const customers = parseCSV(text);
                    
                    if (!customers || !customers.length) {
                        alert("Invalid CSV format or no rows detected");
                        return;
                    }
                    
                    document.getElementById('result-placeholder').style.display = 'none';
                    document.getElementById('batch-stats').style.display = 'none';
                    document.getElementById('batch-table-container').style.display = 'none';
                    document.getElementById('loading').style.display = 'flex';
                    
                    try {
                        const response = await fetch('/batch_predict', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json'
                            },
                            body: JSON.stringify(customers)
                        });
                        
                        if (!response.ok) {
                            const err = await response.json();
                            throw new Error(err.detail || 'Batch processing failed');
                        }
                        
                        const res = await response.json();
                        displayBatchResult(res.predictions);
                    } catch (err) {
                        alert(err.message);
                        document.getElementById('result-placeholder').style.display = 'block';
                    } finally {
                        document.getElementById('loading').style.display = 'none';
                    }
                };
                reader.readAsText(file);
            }

            function parseCSV(text) {
                const lines = text.split(/\\r?\\n/);
                if (lines.length < 2) return null;
                
                const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, ''));
                const list = [];
                
                for (let i = 1; i < lines.length; i++) {
                    if (!lines[i].trim()) continue;
                    
                    const values = lines[i].split(',').map(v => v.trim().replace(/^"|"$/g, ''));
                    if (values.length < headers.length) continue;
                    
                    const obj = {};
                    for (let j = 0; j < headers.length; j++) {
                        const header = headers[j];
                        const val = values[j];
                        
                        // Parse values based on schema types
                        if (['recency_days', 'frequency_180d', 'category_diversity_180d', 'ticket_count_90d', 'days_since_signup', 'sessions_30d', 'product_views_30d', 'cart_adds_30d', 'wishlist_adds_30d', 'abandoned_carts_30d', 'email_opens_30d', 'campaign_clicks_30d', 'last_visit_days_ago'].includes(header)) {
                            obj[header] = parseInt(val) || 0;
                        } else if (['monetary_180d', 'return_rate_180d', 'avg_discount_pct_180d', 'avg_rating_180d', 'negative_ticket_rate_90d', 'avg_resolution_hours_90d'].includes(header)) {
                            obj[header] = parseFloat(val) || 0.0;
                        } else if (header === 'loyalty_tier' && (val === '' || val.toLowerCase() === 'nan' || val.toLowerCase() === 'null')) {
                            obj[header] = "None";
                        } else {
                            obj[header] = val;
                        }
                    }
                    list.push(obj);
                }
                return list;
            }

            function displayBatchResult(predictions) {
                const total = predictions.length;
                let high = 0;
                let low = 0;
                
                const tbody = document.getElementById('batch-table-body');
                tbody.innerHTML = '';
                
                predictions.forEach((pred, index) => {
                    if (pred.risk_level === 'high') high++;
                    else if (pred.risk_level === 'low') low++;
                    
                    const row = document.createElement('tr');
                    
                    // Risk level indicator
                    const riskCell = document.createElement('td');
                    const indicator = document.createElement('span');
                    indicator.className = 'risk-indicator ' + pred.risk_level;
                    riskCell.appendChild(indicator);
                    riskCell.appendChild(document.createTextNode(pred.risk_level.toUpperCase()));
                    
                    // Action Cell
                    let action = 'Monitor';
                    let actionColor = 'var(--text-muted)';
                    if (pred.risk_level === 'high') {
                        action = 'TRIGGER INR 30 CAMPAIGN';
                        actionColor = 'var(--danger)';
                    } else if (pred.risk_level === 'medium') {
                        action = 'CRM Watchlist';
                        actionColor = 'var(--warning)';
                    }
                    
                    row.innerHTML = `
                        <td>${index + 1}</td>
                        <td><span class="risk-indicator ${pred.risk_level}"></span>${pred.risk_level.toUpperCase()}</td>
                        <td style="font-weight:600">${(pred.churn_probability * 100).toFixed(1)}%</td>
                        <td style="color:${actionColor};font-weight:600">${action}</td>
                        <td style="color:var(--text-muted)">${pred.risk_explanation}</td>
                    `;
                    
                    tbody.appendChild(row);
                });
                
                document.getElementById('stat-total').innerText = total;
                document.getElementById('stat-high').innerText = high + ` (${((high/total)*100).toFixed(0)}%)`;
                document.getElementById('stat-low').innerText = (total - high) + ` (${(((total-high)/total)*100).toFixed(0)}%)`;
                
                document.getElementById('batch-stats').style.display = 'block';
                document.getElementById('batch-table-container').style.display = 'block';
                
                document.getElementById('result-placeholder').style.display = 'none';
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content, status_code=200)
