import numpy as np
import pandas as pd
import joblib

from features import FEATURES, add_features

df = add_features(pd.read_csv("customers.csv"))   # adds the new usage_change clue
model = joblib.load("model.joblib")

future = df[df.month > 9]                                 # the months the model never studied
chance = model.predict_proba(future[FEATURES])[:, 1]      # each customer's churn chance
left = future.churned.values                              # who really left (1) or stayed (0)

# Pretend money numbers - change these and see what happens!
VALUE = 200        # money we keep when a leaving customer is saved
COST = 25          # cost of sending one offer
SAVE_RATE = 0.4    # share of leavers who accept the offer and stay

best_cutoff, best_profit = None, -1e9
for cutoff in np.arange(0.05, 0.95, 0.05):
    contact = chance >= cutoff                            # True for people we send an offer to
    earned = left[contact].sum() * SAVE_RATE * VALUE      # money from saved customers
    spent = contact.sum() * COST                          # money spent on offers
    profit = earned - spent
    print(f"cutoff {cutoff:.2f}: contact {contact.sum():4d} people -> profit ${profit:,.0f}")
    if profit > best_profit:
        best_cutoff, best_profit = cutoff, profit

print()
print(f"Best cutoff: {best_cutoff:.2f}  (profit ${best_profit:,.0f})")
print("Contact nobody: profit $0")
everyone = left.sum() * SAVE_RATE * VALUE - len(left) * COST
print(f"Contact everybody: profit ${everyone:,.0f}")