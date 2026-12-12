"""
Churn Prediction API (FastAPI).

Run from the project root:
    python -m uvicorn api.main:app
then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

To serve the model registered in MLflow instead of the joblib file (Windows CMD):
    set MODEL_SOURCE=mlflow
    python -m uvicorn api.main:app
"""
import sys
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schemas import CustomerFeatures, ModelInfo, Prediction  # noqa: E402
from service import ChurnService  # noqa: E402

svc = ChurnService()

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description=(
        "Predicts the probability that a subscription customer cancels in the **next 90 days**.\n\n"
        f"Model: **{svc.model_name}** (loaded from {svc.source}).\n\n"
        "- `GET /customers/{customer_id}`: risk of an existing active customer (try `C17541`)\n"
        "- `GET /customers/at-risk`: the riskiest active customers\n"
        "- `POST /predict`: score a customer from their features (e.g. sent by another system)\n"
    ),
)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "model": svc.model_name, "active_customers": len(svc.current_scored)}


@app.get("/model", response_model=ModelInfo, tags=["System"])
def model_info():
    return svc.info()


@app.get("/customers/at-risk", response_model=list[Prediction], tags=["Customers"])
def at_risk_customers(
    tier: Optional[Literal["High", "Medium", "Low"]] = Query("High", description="Risk tier to list"),
    limit: int = Query(20, ge=1, le=500, description="How many customers to return"),
):
    """Active customers sorted from highest to lowest churn probability."""
    return svc.at_risk(tier, limit)


@app.get("/customers/{customer_id}", response_model=Prediction, tags=["Customers"])
def customer_risk(customer_id: str):
    """Churn risk of an existing active customer, e.g. `C17541`."""
    result = svc.customer(customer_id)
    if result is None:
        raise HTTPException(status_code=404,
                            detail=f"{customer_id} is not an active customer (unknown ID or already churned)")
    return result


@app.post("/predict", response_model=Prediction, tags=["Predict"])
def predict(customer: CustomerFeatures):
    """Score one customer from their features. The example body is a real high-risk customer."""
    return svc.predict([customer.model_dump()])[0]


@app.post("/predict/batch", response_model=list[Prediction], tags=["Predict"])
def predict_batch(customers: list[CustomerFeatures]):
    """Score up to 1,000 customers in one call."""
    if len(customers) > 1000:
        raise HTTPException(status_code=413, detail="Send at most 1,000 customers per request")
    return svc.predict([c.model_dump() for c in customers])
