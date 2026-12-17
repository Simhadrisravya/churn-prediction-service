import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 5000

df = pd.DataFrame({
    "months_with_us": rng.integers(1, 60, n),
    "monthly_bill": rng.uniform(20, 100, n).round(2),
    "support_calls": rng.poisson(1, n),
    "days_since_last_login": rng.integers(0, 60, n),
    "month": rng.integers(1, 13, n),
})

# NEW: how much each customer used our service
df["usage_last_month"] = rng.uniform(5, 50, n).round(1)
df["usage_this_month"] = (df.usage_last_month * (1 + rng.normal(0, 0.3, n))).clip(lower=0.5).round(1)
usage_change = (df.usage_this_month - df.usage_last_month) / df.usage_last_month

# Secret rule: now a DROP in usage also makes people leave
score = (-2 + 0.04 * df.days_since_last_login + 0.4 * df.support_calls
         - 0.03 * df.months_with_us - 2.0 * usage_change)
chance = 1 / (1 + np.exp(-score))
df["churned"] = (rng.random(n) < chance).astype(int)

df.to_csv("customers.csv", index=False)
print("Share of customers who left:", df.churned.mean())