"""
Snapshot-based feature engineering for churn prediction.

For a snapshot date S:
  * population = customers who signed up on or before S and had NOT churned by S
  * features   = built ONLY from data dated on or before S   (no peeking into the future)
  * label      = 1 if the customer churns in the 90 days after S, else 0

Many quarterly snapshots are stacked into one modeling dataset and split by TIME:
  train      : snapshots up to 2025-03-31
  validation : snapshot 2025-06-30   (pick the model and the decision threshold)
  test       : snapshot 2025-09-30   (final, untouched out-of-time evaluation)
  scoring    : snapshot 2025-12-31   (today - no label yet, this is what we predict)

Run from the project root (after python src/cleaning.py):
    python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
HORIZON_DAYS = 90

TRAIN_SNAPSHOTS = pd.date_range("2022-06-30", "2025-03-31", freq="QE")
VALID_SNAPSHOT = pd.Timestamp("2025-06-30")
TEST_SNAPSHOT = pd.Timestamp("2025-09-30")
SCORING_SNAPSHOT = pd.Timestamp("2025-12-31")

CONTRACT_MONTHS = {"Monthly": 1, "Quarterly": 3, "Annual": 12}

CATEGORICAL = ["contract_type", "plan_type", "customer_type", "acquisition_channel",
               "primary_device", "region", "gender", "payment_method"]
NUMERIC = ["tenure_months", "age", "age_missing", "monthly_price", "auto_renew", "had_promo",
           "months_since_promo_end", "months_to_renewal", "plan_changes", "downgraded_90d",
           "hours_last_month", "hours_3m", "active_days_3m", "sessions_3m", "zero_usage_months_3m",
           "usage_trend", "tickets_30d", "tickets_90d", "technical_tickets_90d", "billing_tickets_90d",
           "unresolved_tickets_90d", "avg_resolution_hours_90d", "satisfaction_90d", "rated_90d",
           "failed_payments_90d", "failed_payments_total"]
FEATURES = CATEGORICAL + NUMERIC
ID_COLS = ["customer_id", "snapshot_date"]
TARGET = "churn_90d"


# ---------------------------------------------------------------- load
def load_clean(data_dir=DATA):
    t = {
        "customers": pd.read_csv(data_dir / "customers.csv", parse_dates=["signup_date", "birth_date"]),
        "subscriptions": pd.read_csv(data_dir / "subscriptions.csv", parse_dates=["start_date", "end_date"]),
        "transactions": pd.read_csv(data_dir / "transactions.csv", parse_dates=["transaction_date"]),
        "support_tickets": pd.read_csv(data_dir / "support_tickets.csv", parse_dates=["created_at"]),
        "usage_monthly": pd.read_csv(data_dir / "usage_monthly.csv"),
    }
    subs = t["subscriptions"].sort_values(["customer_id", "start_date", "subscription_id"])
    last = subs.groupby("customer_id").tail(1).set_index("customer_id")
    # the churn date of each customer (NaT if still active) - used ONLY to build the population and label
    t["churn_date"] = last["end_date"].where(last["status"] == "Cancelled")
    t["subscriptions"] = subs
    t["usage_monthly"]["month_end"] = pd.PeriodIndex(t["usage_monthly"]["month"], freq="M").to_timestamp("M")
    return t


# ---------------------------------------------------------------- one snapshot
def build_snapshot(t, snapshot, with_label=True):
    S = pd.Timestamp(snapshot)
    d90, d30 = S - pd.Timedelta(days=90), S - pd.Timedelta(days=30)
    cust, churn_date = t["customers"].set_index("customer_id"), t["churn_date"]

    # ---- population: signed up by S and still a customer on S
    alive = (cust["signup_date"] <= S) & ~(churn_date.reindex(cust.index) <= S)
    df = cust.loc[alive, ["signup_date", "birth_date", "age_missing", "customer_type",
                          "acquisition_channel", "primary_device", "region", "gender"]].copy()
    ids = df.index

    # ---- profile
    df["tenure_months"] = ((S - df["signup_date"]).dt.days / 30.44).round(1)
    age_now = (S - df["birth_date"]).dt.days / 365.25
    age_fill = cust.loc[ids, "age_at_signup"] + (S - df["signup_date"]).dt.days / 365.25
    df["age"] = age_now.fillna(age_fill).round(1)

    # ---- subscription as it was on S (never look at status/end_date: they describe the future)
    subs = t["subscriptions"]
    s = subs[(subs["start_date"] <= S) & subs["customer_id"].isin(ids)]
    cur = s.groupby("customer_id").tail(1).set_index("customer_id")
    df["contract_type"] = cur["contract_type"]
    df["plan_type"] = cur["plan_type"]
    df["monthly_price"] = cur["list_price"]
    df["auto_renew"] = cur["auto_renew"]
    first = s.groupby("customer_id").head(1).set_index("customer_id")
    df["had_promo"] = (first["promo_months"] > 0).astype(int)
    promo_end = first["start_date"] + pd.to_timedelta(first["promo_months"] * 30.44, unit="D")
    df["months_since_promo_end"] = np.where(
        df["had_promo"] == 1, ((S - promo_end).dt.days / 30.44).round(1), -1)   # -1 = never had a promo
    months_in_sub = ((S - cur["start_date"]).dt.days / 30.44)
    term = cur["contract_type"].map(CONTRACT_MONTHS)
    df["months_to_renewal"] = (term - np.mod(months_in_sub, term)).round(1)
    df["plan_changes"] = s.groupby("customer_id").size() - 1
    order = {"Basic": 0, "Standard": 1, "Premium": 2}
    s2 = s.assign(rank=s["plan_type"].map(order))
    s2["down"] = s2.groupby("customer_id")["rank"].diff() < 0
    df["downgraded_90d"] = (s2[s2["down"] & (s2["start_date"] > d90)]
                            .groupby("customer_id").size().reindex(ids, fill_value=0).clip(upper=1))

    # ---- usage (monthly table: only months that ended on or before S)
    u = t["usage_monthly"]
    u = u[(u["month_end"] <= S) & u["customer_id"].isin(ids)].sort_values(["customer_id", "month"])
    g_last3 = u.groupby("customer_id").tail(3).groupby("customer_id")
    df["hours_last_month"] = u.groupby("customer_id")["hours_watched"].last()
    df["hours_3m"] = g_last3["hours_watched"].mean()
    df["active_days_3m"] = g_last3["active_days"].mean()
    df["sessions_3m"] = g_last3["sessions"].mean()
    df["zero_usage_months_3m"] = g_last3["active_days"].apply(lambda x: (x == 0).sum())
    prev3 = u.groupby("customer_id").nth(slice(-6, -3)).groupby("customer_id")["hours_watched"].mean()
    df["usage_trend"] = (df["hours_3m"] / prev3).clip(0, 5)    # <1 means usage is falling

    # ---- support tickets (cancellation tickets excluded: they are a consequence of churn)
    k = t["support_tickets"]
    k = k[(k["created_at"] <= S) & (k["created_at"] > d90) & (k["category"] != "Cancellation")
          & k["customer_id"].isin(ids)]
    kg = k.groupby("customer_id")
    df["tickets_90d"] = kg.size()
    df["tickets_30d"] = k[k["created_at"] > d30].groupby("customer_id").size()
    df["technical_tickets_90d"] = k[k["category"] == "Technical"].groupby("customer_id").size()
    df["billing_tickets_90d"] = k[k["category"] == "Billing"].groupby("customer_id").size()
    df["unresolved_tickets_90d"] = kg["is_resolved"].apply(lambda x: (x == 0).sum())
    df["avg_resolution_hours_90d"] = kg["resolution_hours"].mean()
    df["satisfaction_90d"] = kg["satisfaction_score"].mean()
    df["rated_90d"] = df["satisfaction_90d"].notna().astype(int)

    # ---- payments
    tx = t["transactions"]
    tx = tx[(tx["transaction_date"] <= S) & tx["customer_id"].isin(ids)]
    failed = tx[tx["status"] == "Failed"]
    df["failed_payments_total"] = failed.groupby("customer_id").size()
    df["failed_payments_90d"] = failed[failed["transaction_date"] > d90].groupby("customer_id").size()
    df["payment_method"] = tx.groupby("customer_id")["payment_method"].agg(lambda x: x.mode().iat[0])

    # ---- missing values that have a clear meaning
    zero_if_missing = ["tickets_90d", "tickets_30d", "technical_tickets_90d", "billing_tickets_90d",
                       "unresolved_tickets_90d", "failed_payments_total", "failed_payments_90d",
                       "zero_usage_months_3m"]
    df[zero_if_missing] = df[zero_if_missing].fillna(0)
    df["usage_trend"] = df["usage_trend"].fillna(1.0)               # under 6 months of history = no trend
    df["payment_method"] = df["payment_method"].fillna("Unknown")
    # satisfaction_90d / avg_resolution_hours_90d stay NaN when there was no ticket;
    # the model pipeline imputes them and rated_90d tells the model whether a rating existed

    df = df.reset_index()[["customer_id"] + FEATURES]
    df.insert(1, "snapshot_date", S.strftime("%Y-%m-%d"))

    # ---- label: churned within the next 90 days?
    if with_label:
        cd = churn_date.reindex(df["customer_id"]).values
        df[TARGET] = ((cd > np.datetime64(S)) &
                      (cd <= np.datetime64(S + pd.Timedelta(days=HORIZON_DAYS)))).astype(int)
    return df


# ---------------------------------------------------------------- all snapshots
def build_datasets(t=None):
    t = t or load_clean()
    train = pd.concat([build_snapshot(t, s) for s in TRAIN_SNAPSHOTS], ignore_index=True)
    valid = build_snapshot(t, VALID_SNAPSHOT)
    test = build_snapshot(t, TEST_SNAPSHOT)
    scoring = build_snapshot(t, SCORING_SNAPSHOT, with_label=False)
    return {"train": train, "valid": valid, "test": test, "scoring": scoring}


def main():
    sets = build_datasets()
    out = DATA / "model"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'set':<9}{'snapshots':>10}{'rows':>9}{'churn rate (90d)':>18}")
    for name, df in sets.items():
        df.to_csv(out / f"{name}.csv", index=False)
        rate = f"{df[TARGET].mean():.1%}" if TARGET in df else "  (to predict)"
        print(f"{name:<9}{df['snapshot_date'].nunique():>10}{len(df):>9,}{rate:>18}")
    print(f"\n{len(FEATURES)} features ({len(CATEGORICAL)} categorical, {len(NUMERIC)} numeric)")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
