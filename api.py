from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

from features import FEATURES, add_features
from reasons import CLUES, explain

app = FastAPI()
model = joblib.load("model.joblib")
NORMAL = pd.read_csv("customers.csv")[CLUES].median()    # what a "normal" customer looks like


class Customer(BaseModel):
    months_with_us: int
    monthly_bill: float
    support_calls: int
    days_since_last_login: int
    usage_last_month: float
    usage_this_month: float


@app.post("/predict")
def predict(c: Customer):
    customer = c.model_dump()
    row = add_features(pd.DataFrame([customer]))[FEATURES]
    chance = float(model.predict_proba(row)[0, 1])
    risk = "high" if chance > 0.5 else "medium" if chance > 0.25 else "low"
    return {"churn_chance": round(chance, 3), "risk": risk, "reasons": explain(model, customer, NORMAL)}