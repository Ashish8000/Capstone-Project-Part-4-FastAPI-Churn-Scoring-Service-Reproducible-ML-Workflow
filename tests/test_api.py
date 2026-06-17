from fastapi.testclient import TestClient
from app.main import app, OPTIMAL_THRESHOLD

client = TestClient(app)

def test_health_check():
    """
    Test GET /health returns expected API state.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "1.0.0"
    assert data["selected_threshold"] == OPTIMAL_THRESHOLD

def test_single_predict_low_risk():
    """
    Test POST /predict with a highly active, low-risk customer profile.
    """
    payload = {
        "city_tier": "Tier 1",
        "age_group": "25-34",
        "acquisition_channel": "Instagram",
        "loyalty_tier": "Silver",
        "preferred_category": "Skin Care",
        "marketing_consent": "Yes",
        "recency_days": 10,
        "frequency_180d": 5,
        "monetary_180d": 3000.0,
        "return_rate_180d": 0.0,
        "avg_discount_pct_180d": 0.05,
        "avg_rating_180d": 4.8,
        "category_diversity_180d": 3,
        "ticket_count_90d": 0,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0,
        "days_since_signup": 300,
        "sessions_30d": 15,
        "product_views_30d": 50,
        "cart_adds_30d": 10,
        "wishlist_adds_30d": 5,
        "abandoned_carts_30d": 0,
        "email_opens_30d": 10,
        "campaign_clicks_30d": 3,
        "last_visit_days_ago": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "risk_level" in data
    assert "risk_explanation" in data
    assert data["predicted_class"] == (1 if data["churn_probability"] >= OPTIMAL_THRESHOLD else 0)
    assert data["risk_level"] in ["low", "medium", "high"]
    assert "Stable retention risk" in data["risk_explanation"]

def test_single_predict_high_risk():
    """
    Test POST /predict with an inactive, high-risk customer profile.
    """
    payload = {
        "city_tier": "Tier 3",
        "age_group": "18-24",
        "acquisition_channel": "Marketplace",
        "loyalty_tier": "None",
        "preferred_category": "Skin Care",
        "marketing_consent": "No",
        "recency_days": 90,
        "frequency_180d": 1,
        "monetary_180d": 200.0,
        "return_rate_180d": 0.5,
        "avg_discount_pct_180d": 0.40,
        "avg_rating_180d": 2.0,
        "category_diversity_180d": 1,
        "ticket_count_90d": 4,
        "negative_ticket_rate_90d": 0.8,
        "avg_resolution_hours_90d": 48.0,
        "days_since_signup": 10,
        "sessions_30d": 1,
        "product_views_30d": 2,
        "cart_adds_30d": 0,
        "wishlist_adds_30d": 0,
        "abandoned_carts_30d": 2,
        "email_opens_30d": 0,
        "campaign_clicks_30d": 0,
        "last_visit_days_ago": 28
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "risk_level" in data
    assert "risk_explanation" in data
    assert data["predicted_class"] == (1 if data["churn_probability"] >= OPTIMAL_THRESHOLD else 0)
    assert data["risk_level"] in ["low", "medium", "high"]
    assert "Elevated churn risk" in data["risk_explanation"]

def test_invalid_input_validation():
    """
    Test input validation handles range errors and invalid categories, returning 422.
    """
    # Test case 1: Invalid category for city_tier
    payload_invalid_cat = {
        "city_tier": "Tier 4",  # Invalid city tier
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
        "ticket_count_90d": 0,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0,
        "days_since_signup": 120,
        "sessions_30d": 8,
        "product_views_30d": 25,
        "cart_adds_30d": 3,
        "wishlist_adds_30d": 2,
        "abandoned_carts_30d": 1,
        "email_opens_30d": 5,
        "campaign_clicks_30d": 1,
        "last_visit_days_ago": 4
    }
    response = client.post("/predict", json=payload_invalid_cat)
    assert response.status_code == 422

    # Test case 2: Invalid negative bounds for numeric variables
    payload_invalid_num = {
        "city_tier": "Tier 1",
        "age_group": "25-34",
        "acquisition_channel": "Instagram",
        "loyalty_tier": "Silver",
        "preferred_category": "Skin Care",
        "marketing_consent": "Yes",
        "recency_days": -10,  # Invalid negative recency
        "frequency_180d": 2,
        "monetary_180d": 1250.50,
        "return_rate_180d": 0.0,
        "avg_discount_pct_180d": 0.10,
        "avg_rating_180d": 4.5,
        "category_diversity_180d": 2,
        "ticket_count_90d": 0,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0,
        "days_since_signup": 120,
        "sessions_30d": 8,
        "product_views_30d": 25,
        "cart_adds_30d": 3,
        "wishlist_adds_30d": 2,
        "abandoned_carts_30d": 1,
        "email_opens_30d": 5,
        "campaign_clicks_30d": 1,
        "last_visit_days_ago": 4
    }
    response = client.post("/predict", json=payload_invalid_num)
    assert response.status_code == 422

def test_batch_predict():
    """
    Test POST /batch_predict returns expected lists of predictions.
    """
    payloads = [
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
            "ticket_count_90d": 0,
            "negative_ticket_rate_90d": 0.0,
            "avg_resolution_hours_90d": 0.0,
            "days_since_signup": 120,
            "sessions_30d": 8,
            "product_views_30d": 25,
            "cart_adds_30d": 3,
            "wishlist_adds_30d": 2,
            "abandoned_carts_30d": 1,
            "email_opens_30d": 5,
            "campaign_clicks_30d": 1,
            "last_visit_days_ago": 4
        },
        {
            "city_tier": "Tier 3",
            "age_group": "45+",
            "acquisition_channel": "Organic",
            "loyalty_tier": "None",
            "preferred_category": "Wellness",
            "marketing_consent": "No",
            "recency_days": 100,
            "frequency_180d": 0,
            "monetary_180d": 0.0,
            "return_rate_180d": 0.0,
            "avg_discount_pct_180d": 0.0,
            "avg_rating_180d": 0.0,
            "category_diversity_180d": 0,
            "ticket_count_90d": 1,
            "negative_ticket_rate_90d": 1.0,
            "avg_resolution_hours_90d": 12.0,
            "days_since_signup": 150,
            "sessions_30d": 0,
            "product_views_30d": 0,
            "cart_adds_30d": 0,
            "wishlist_adds_30d": 0,
            "abandoned_carts_30d": 0,
            "email_opens_30d": 1,
            "campaign_clicks_30d": 0,
            "last_visit_days_ago": 30
        }
    ]
    response = client.post("/batch_predict", json=payloads)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 2
    for pred in data["predictions"]:
        assert "churn_probability" in pred
        assert "predicted_class" in pred
        assert "risk_level" in pred
        assert "risk_explanation" in pred
