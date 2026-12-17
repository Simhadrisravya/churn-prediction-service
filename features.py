FEATURES = ["months_with_us", "monthly_bill", "support_calls", "days_since_last_login",
            "usage_this_month", "usage_change"]
OLD_FEATURES = FEATURES[:4]


def add_features(df):
    df = df.copy()
    df["usage_change"] = (df.usage_this_month - df.usage_last_month) / df.usage_last_month.clip(lower=0.1)
    return df