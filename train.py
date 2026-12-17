import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, OLD_FEATURES, add_features

df = add_features(pd.read_csv("customers.csv"))
past = df[df.month <= 9]
future = df[df.month > 9]


def exam(model, cols, name):
    model.fit(past[cols], past.churned)
    score = roc_auc_score(future.churned, model.predict_proba(future[cols])[:, 1])
    print(f"{name:45s} {score:.3f}")
    return model, score


exam(make_pipeline(StandardScaler(), LogisticRegression()), OLD_FEATURES, "1. Simple model, old clues")
exam(GradientBoostingClassifier(), OLD_FEATURES, "2. Smart model, old clues")
simple_new, s3 = exam(make_pipeline(StandardScaler(), LogisticRegression()), FEATURES, "3. Simple model, NEW clues")
smart_new, s4 = exam(GradientBoostingClassifier(), FEATURES, "4. Smart model, NEW clues")

best = smart_new if s4 >= s3 else simple_new
joblib.dump(best, "model.joblib")
print("\nSaved the better of models 3 and 4.")