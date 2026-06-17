# Model Monitoring & Observability Plan: Customer Churn Scoring Service

This document defines the post-deployment monitoring strategy to detect model degradation, track business outcomes, and maintain service reliability in production.

---

## 1. Data Drift Monitoring
Data drift occurs when the statistical properties of the model's input features shift over time. This leads to performance decay as the model is scored on data differing from its training baseline.

### What to Track
*   **Top Feature Distributions**: Monitor feature importances (e.g., `days_since_signup`, `recency_days`, `last_visit_days_ago`, `monetary_180d`, and `sessions_30d`) which drive >70% of predictions.
*   **Acquisition Mix Shifts**: Monitor the ratio of customers arriving via `acquisition_channel` (e.g., if Instagram campaigns spike relative to Referral/Organic traffic).
*   **App Interaction Trends**: Monitor average sessions, views, and abandoned carts monthly to detect shifts in baseline user activity.

### Metrics & Methodology
*   **Population Stability Index (PSI)**: Calculate PSI monthly comparing production data against the training split.
    *   `PSI < 0.10`: Stable (no action).
    *   `0.10 <= PSI < 0.25`: Marginal Drift (alert; investigate marketing campaigns or data entry issues).
    *   `PSI >= 0.25`: Significant Drift (warning; trigger model retraining).
*   **Statistical Tests**: Use Kolmogorov-Smirnov (KS) tests for continuous RFM metrics and Chi-Square tests for categorical features (e.g., `loyalty_tier` distributions).

---

## 2. Prediction Distribution Monitoring
Tracking the scoring engine's output distribution helps identify concept shifts and silent data errors before outcomes are formally labeled (which requires a 60-day lag).

### What to Track
*   **Mean Churn Probability**: Track the moving average of predicted churn probabilities daily.
*   **Risk Level Volume**: Monitor the percentage of predictions flagged as `high`, `medium`, and `low` risk.
*   **Threshold Trigger Rate**: Track the daily rate at which the optimal action threshold of `0.19` is exceeded.

### Alerts & Thresholds
*   **Anomaly Detection**: Set a threshold of ±15% deviation in the rate of `high` risk alerts (default training baseline is ~47% churn rate). A sudden drop or spike indicates potential upstream data corruption (e.g., web event tracking failure).

---

## 3. Business Outcome Tracking
Evaluating the financial and retention outcomes of targeted CRM activities ensures the model generates positive ROI.

### What to Track
*   **Target Group Success Rate**: Measure the fraction of customers targeted with the ₹30 discount code who execute a purchase in the 60-day window (expected baseline is **20% success rate**).
*   **Net Business Savings**: Calculate actual net savings using:
    $$\text{Net Savings} = (\text{True Churners Saved} \times \text{₹800 Value}) - (\text{Total Targeted Customers} \times \text{₹30 Cost})$$
    Evaluate if it aligns with our target performance (approx. ₹18,240 per 336 customer test cohort).
*   **Holdout Evaluation**: Maintain a random 10% holdout group of high-risk customers who are *not* sent the promotional code to verify the lift and success rates of the retention campaigns.

---

## 4. API & System Metrics
System reliability metrics ensure that the service level agreements (SLAs) are met, keeping the scoring microservice highly available for CRM triggers.

### What to Track
*   **Latency SLAs**:
    *   `p50` latency: < 50ms
    *   `p95` latency: < 100ms
    *   `p99` latency: < 200ms
*   **HTTP Error Rates**: Monitor the count of `422 Unprocessable Entity` (input validation failures) and `5xx Internal Server Error` (model/system failures). An increase in 422 errors indicates changes in upstream CRM schema definitions.
*   **Throughput**: Request volume (RPM - requests per minute) to support auto-scaling policies.

---

## 5. Model Retraining Triggers
To combat model degradation, we implement a hybrid retraining schedule based on calendar time and performance indicators:

### Scheduled Retraining
*   **Standard Cycle**: Retrain the model every **90 days** using the most recent 180-day rolling window of transactional, service, and event history. This accounts for seasonality and adjustments in baseline purchase frequencies.

### Event-Driven Retraining
Retraining will be triggered immediately if any of the following parameters are violated:
1.  **Recall Decay**: If test holdout recall falls below **85%** (baseline: 94.6%).
2.  **Significant Drift**: If PSI for any of the top 3 features (`days_since_signup`, `recency_days`, or `last_visit_days_ago`) exceeds **0.25** for two consecutive weeks.
3.  **Performance Decay**: If ROC-AUC on holdout validation data drops below **0.80** (baseline: 0.87).
4.  **Campaign Success Drops**: If retention campaign response drops below **12%** for targeted cohorts (baseline: 20%).
