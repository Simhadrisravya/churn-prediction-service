from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

HAPPY = {"months_with_us": 50, "monthly_bill": 40, "support_calls": 0, "days_since_last_login": 1,
         "usage_last_month": 30, "usage_this_month": 32}
SAD = {"months_with_us": 2, "monthly_bill": 40, "support_calls": 5, "days_since_last_login": 50,
       "usage_last_month": 30, "usage_this_month": 10}


def test_unhappy_scores_higher_than_happy():
    p_happy = client.post("/predict", json=HAPPY).json()["churn_chance"]
    p_sad = client.post("/predict", json=SAD).json()["churn_chance"]
    assert p_sad > p_happy


def test_answer_includes_three_reasons():
    answer = client.post("/predict", json=SAD).json()
    assert len(answer["reasons"]) == 3
    assert answer["reasons"][0]["effect"] == "pushes risk UP"


def test_bad_input_is_rejected():
    bad = {**SAD, "months_with_us": "banana"}
    assert client.post("/predict", json=bad).status_code == 422