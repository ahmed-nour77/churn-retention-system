"""Request and response models for the churn API (validated automatically by FastAPI)."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
    "contract_type": "Monthly", "plan_type": "Basic", "customer_type": "Student",
    "acquisition_channel": "Organic", "primary_device": "Tablet", "region": "Delta", "gender": "Male",
    "payment_method": "E-Wallet", "tenure_months": 1.9, "age": 20.7, "age_missing": 0,
    "monthly_price": 9.99, "auto_renew": 0, "had_promo": 1, "months_since_promo_end": -1.1,
    "months_to_renewal": 0.0, "plan_changes": 0, "downgraded_90d": 0, "hours_last_month": 3.9,
    "hours_3m": 3.25, "active_days_3m": 6.5, "sessions_3m": 13.5, "zero_usage_months_3m": 0,
    "usage_trend": 1.0, "tickets_30d": 0, "tickets_90d": 0, "technical_tickets_90d": 0,
    "billing_tickets_90d": 0, "unresolved_tickets_90d": 0, "avg_resolution_hours_90d": None,
    "satisfaction_90d": None, "rated_90d": 0, "failed_payments_90d": 1, "failed_payments_total": 1,
}


class CustomerFeatures(BaseModel):
    """The 34 model features of one customer, as of today."""
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})

    # ---- profile and subscription
    contract_type: Literal["Monthly", "Quarterly", "Annual"]
    plan_type: Literal["Basic", "Standard", "Premium"]
    customer_type: Literal["Individual", "Family", "Student"]
    acquisition_channel: Literal["Organic", "Paid Ads", "Referral", "Social Media", "Partner"]
    primary_device: Literal["Mobile", "Smart TV", "Web", "Tablet", "Unknown"] = "Unknown"
    region: Literal["Cairo", "Giza", "Alexandria", "Delta", "Canal", "Upper Egypt"]
    gender: Literal["Male", "Female"]
    payment_method: Literal["Credit Card", "Debit Card", "E-Wallet", "PayPal", "Unknown"] = "Unknown"
    tenure_months: float = Field(ge=0, description="Months since signup")
    age: float = Field(ge=16, le=100)
    age_missing: int = Field(0, ge=0, le=1)
    monthly_price: float = Field(gt=0, description="Monthly list price in USD")
    auto_renew: int = Field(ge=0, le=1)
    had_promo: int = Field(0, ge=0, le=1)
    months_since_promo_end: float = Field(-1, description="-1 if the customer never had a promo")
    months_to_renewal: float = Field(ge=0)
    plan_changes: int = Field(0, ge=0)
    downgraded_90d: int = Field(0, ge=0, le=1)
    # ---- usage
    hours_last_month: float = Field(ge=0)
    hours_3m: float = Field(ge=0, description="Average monthly viewing hours, last 3 months")
    active_days_3m: float = Field(ge=0, le=31)
    sessions_3m: float = Field(ge=0)
    zero_usage_months_3m: int = Field(0, ge=0, le=3)
    usage_trend: float = Field(1.0, ge=0, description="Last 3 months / previous 3 months (1 = stable)")
    # ---- support
    tickets_30d: int = Field(0, ge=0)
    tickets_90d: int = Field(0, ge=0)
    technical_tickets_90d: int = Field(0, ge=0)
    billing_tickets_90d: int = Field(0, ge=0)
    unresolved_tickets_90d: int = Field(0, ge=0)
    avg_resolution_hours_90d: Optional[float] = Field(None, ge=0)
    satisfaction_90d: Optional[float] = Field(None, ge=1, le=5)
    rated_90d: int = Field(0, ge=0, le=1)
    # ---- payments
    failed_payments_90d: int = Field(0, ge=0)
    failed_payments_total: int = Field(0, ge=0)


class Prediction(BaseModel):
    customer_id: Optional[str] = None
    name: Optional[str] = None
    churn_probability: float = Field(description="Probability of cancelling in the next 90 days")
    will_churn: bool = Field(description="True if the probability is above the model's decision threshold")
    risk_tier: Literal["High", "Medium", "Low"]
    reasons: list[str] = Field(description="Plain-language risk flags for the retention team")


class ModelInfo(BaseModel):
    model_name: str
    source: str
    decision_threshold: float
    tier_cutoffs: dict[str, float]
    trained_on_snapshots: list[str]
    n_features: int
    features: list[str]