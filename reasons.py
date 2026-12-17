import pandas as pd

from features import FEATURES, add_features

CLUES = ["months_with_us", "monthly_bill", "support_calls", "days_since_last_login"]


def explain(model, customer, normal, top=3):
    """Return the top reasons a customer looks risky (or safe), using 'what if this clue were normal?'."""
    def chance_of(c):
        row = add_features(pd.DataFrame([c]))[FEATURES]
        return model.predict_proba(row)[0, 1]

    base = chance_of(customer)
    reasons = []
    for clue in CLUES:
        what_if = dict(customer)
        what_if[clue] = normal[clue]
        reasons.append((clue, base - chance_of(what_if)))

    what_if = dict(customer)
    what_if["usage_this_month"] = what_if["usage_last_month"]
    reasons.append(("usage_change", base - chance_of(what_if)))

    reasons.sort(key=lambda r: abs(r[1]), reverse=True)
    return [
        {"clue": clue, "effect": "pushes risk UP" if e > 0 else "pushes risk DOWN", "amount": round(abs(e), 3)}
        for clue, e in reasons[:top]
    ]