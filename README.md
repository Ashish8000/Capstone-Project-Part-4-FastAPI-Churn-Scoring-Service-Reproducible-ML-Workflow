# Churn Scoring Service: FastAPI API & Reproducible ML Workflow

This repository contains a production-grade, self-contained FastAPI microservice to score customer churn risk (60-day outlook) for our D2C personal care brand. 

It loads a pre-trained Gradient Boosting Classifier pipeline, performs strict input validation using Pydantic models, translates feature inputs into natural language risk explanations, and serves an interactive web dashboard for real-time CRM monitoring.

---

## 1. Repository Structure
```text
├── app/
│   └── main.py              # FastAPI application (schemas, endpoints, explanations, web UI)
├── data/
│   └── rfm_modeling_snapshot.csv  # Modeling snapshot dataset
├── tests/
│   └── test_api.py          # Pytest unit tests for the API
├── model.pkl                # Serialized model pipeline (preprocessors + GB estimator)
├── metrics.json             # Serialized evaluation metrics at 0.19 threshold
├── requirements.txt         # Project package dependencies
├── monitoring_plan.md       # Post-deployment observation and retraining guidelines
└── README.md                # Project documentation (this file)
```

---

## 2. Setting Up the Environment

Ensure you have Python 3.10+ installed. Follow these steps to set up and run the service locally:

### Step 1: Navigate to the Workspace Root
```bash
cd "/Users/prometheus/Desktop/FastAPI Churn Scoring Service & Reproducible ML Workflow"
```

### Step 2: Create and Activate a Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
Run the command below to install all libraries:
```bash
pip install -r requirements.txt
```

---

## 3. Running the API and Dashboard

Start the Uvicorn development server:
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

*   **CRM Web Dashboard**: Open your browser and navigate to [http://127.0.0.1:8000/](http://127.0.0.1:8000/) to access the premium interactive scoring console.
*   **Interactive API Docs (Swagger UI)**: Access [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to view and test all endpoints interactively.

---

## 4. Running the Test Suite

Execute the unit tests using `pytest` to verify API routing, schemas, and prediction performance:
```bash
python -m pytest tests/test_api.py -v
```

---

## 5. Model Retraining (Reproducibility)

To retrain the model and regenerate both `model.pkl` and `metrics.json` from the underlying data snapshot, execute:
```bash
python train_model.py
```

---

## 6. API Endpoint Details

### GET `/health`
Verifies API status and confirms that the serialization pipeline is loaded.

**Sample Curl**:
```bash
curl -X GET http://127.0.0.1:8000/health
```

**Sample Response**:
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "1.0.0",
  "selected_threshold": 0.19
}
```

### POST `/predict`
Scores a single customer profile for churn risk.

**Sample Request**:
```json
{
  "city_tier": "Tier 1",
  "age_group": "25-34",
  "acquisition_channel": "Instagram",
  "loyalty_tier": "Silver",
  "preferred_category": "Skin Care",
  "marketing_consent": "Yes",
  "recency_days": 15,
  "frequency_180d": 2,
  "monetary_180d": 1250.50,
  "return_rate_180d": 0.0,
  "avg_discount_pct_180d": 0.10,
  "avg_rating_180d": 4.5,
  "category_diversity_180d": 2,
  "days_since_signup": 120,
  "sessions_30d": 8,
  "product_views_30d": 25,
  "cart_adds_30d": 3,
  "wishlist_adds_30d": 2,
  "abandoned_carts_30d": 1,
  "email_opens_30d": 5,
  "campaign_clicks_30d": 1,
  "last_visit_days_ago": 4,
  "ticket_count_90d": 0,
  "negative_ticket_rate_90d": 0.0,
  "avg_resolution_hours_90d": 0.0
}
```

**Sample Response (Low Churn Risk)**:
```json
{
  "churn_probability": 0.0462,
  "predicted_class": 0,
  "risk_level": "low",
  "risk_explanation": "Stable retention risk is supported by: recent transaction (15 days ago), established loyalty status (Silver member), high product satisfaction (average rating: 4.5/5.0), and zero support tickets."
}
```

**Sample Response (High Churn Risk)**:
```json
{
  "churn_probability": 0.5401,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Elevated churn risk is driven by: no purchases in 80 days, low browsing engagement (2 sessions), and poor product ratings (average rating: 2.1/5.0)."
}
```

### POST `/batch_predict`
Scores multiple customer profiles. Accepts a list of customer payloads.

**Sample Request**:
```json
[
  {
    "city_tier": "Tier 1",
    "age_group": "25-34",
    "recency_days": 15,
    ...
  },
  {
    "city_tier": "Tier 3",
    "age_group": "45+",
    "recency_days": 120,
    ...
  }
]
```

**Sample Response**:
```json
{
  "predictions": [
    {
      "churn_probability": 0.0462,
      "predicted_class": 0,
      "risk_level": "low",
      "risk_explanation": "Stable retention risk is supported by: recent transaction (15 days ago)."
    },
    {
      "churn_probability": 0.8924,
      "predicted_class": 1,
      "risk_level": "high",
      "risk_explanation": "Elevated churn risk is driven by: no purchase activity in 120 days, and zero sessions in the last 30 days."
    }
  ]
}
```

---

## 7. Model and Source Data Notes

*   **Model Type**: Gradient Boosting Classifier.
*   **Target Definition**: Churn is defined as zero purchases in the 60 days following the snapshot date (`2025-09-30`).
*   **Decision Threshold**: Optimized at **0.19** on the validation split under a financial optimization framework:
    *   Campaign cost: ₹30/customer
    *   Saved customer value: ₹800/customer
    *   Campaign success rate: 20%
*   **Test Performance at 0.19**:
    *   Accuracy: 73.21%
    *   Precision: 66.25%
    *   Recall: 94.64% (captures 94.6% of all true churners)
    *   F1-Score: 77.94%
    *   ROC-AUC: 87.12%

---

## 8. Responsible-Use Notes (Ethical CRM Guidelines)

The CRM and marketing retention teams must adhere to the following principles when acting on model scores:

### How the retention team SHOULD use the API output:
*   **Proactive Retention**: Target customers with `high` risk labels (probability >= 0.19) using high-value retention offers (e.g., the standard ₹30 campaign).
*   **Custom Experience Improvement**: Use the `risk_explanation` fields to tailor support follow-ups. For example, if a high score is driven by high ticket complaints, direct the customer service managers to resolve open tickets rather than sending generic discount codes.
*   **Holdout Validation**: Maintain a strict 10% random holdout group of high-risk customers who *do not* receive marketing offers to continuously test the lift and check if baseline discount redemption matches the 20% conversion success rate.

### How the retention team SHOULD NOT use the API output:
*   **Avoid Service Degradation**: Do not restrict or degrade support quality for high-risk or low-value customers. The scoring engine should only be used to add promotional value, never to subtract service quality.
*   **Excluding Acquisition Channels**: Do not block or exclude acquisition cohorts (e.g., marketplace customers) from regular catalog access simply because they show a higher baseline churn rate.
*   **Differential Pricing Pitfalls**: Do not dynamically inflate standard checkout prices for loyal (low-risk) customers. This will lead to customer trust degradation if pricing differences are exposed.
*   **Treatment of Probability as Certainty**: A 0.25 probability exceeds the threshold for action (0.19) but means the customer has a 75% chance of remaining active. Avoid aggressive spamming that could annoy otherwise engaged users.
