"""
Data cleaning for the churn project.

Reads the raw tables from data/churn.db, fixes the known data-quality issues
(see docs/data_dictionary.md), validates the result, and saves clean tables to
data/processed/*.csv and to the same SQLite database as clean_<table>.

Run from the project root:
    python src/cleaning.py
The notebook notebooks/01_cleaning.ipynb walks through the same steps.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "churn.db"
OUT_DIR = ROOT / "data" / "processed"
REFERENCE_DATE = pd.Timestamp("2025-12-31")   # end of the data

TABLES = ["customers", "subscriptions", "transactions", "support_tickets", "usage_monthly"]

GENDER_MAP = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}
REGION_MAP = {"cairo": "Cairo", "giza": "Giza", "alexandria": "Alexandria", "alex": "Alexandria",
              "delta": "Delta", "canal": "Canal", "upper egypt": "Upper Egypt"}


# ---------------------------------------------------------------- load
def load_raw(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    raw = {t: pd.read_sql(f"SELECT * FROM {t}", con) for t in TABLES}
    con.close()
    return raw


# ---------------------------------------------------------------- profile
def quality_report(tables):
    """One row per table/column: missing values and number of distinct values."""
    rows = []
    for name, df in tables.items():
        for col in df.columns:
            rows.append(dict(table=name, column=col, dtype=str(df[col].dtype),
                             missing=int(df[col].isna().sum()),
                             missing_pct=round(100 * df[col].isna().mean(), 2),
                             unique=int(df[col].nunique())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- clean each table
def clean_customers(df):
    df = df.copy()
    df["gender"] = df["gender"].str.strip().str.lower().map(GENDER_MAP)
    df["region"] = df["region"].str.strip().str.lower().map(REGION_MAP)

    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    age = (df["signup_date"] - df["birth_date"]).dt.days / 365.25
    df.loc[(age < 16) | (age > 90), "birth_date"] = pd.NaT          # impossible birth dates
    df["age_at_signup"] = ((df["signup_date"] - df["birth_date"]).dt.days / 365.25).round(1)

    # missing age -> median age of the same customer type, and keep a flag
    df["age_missing"] = df["age_at_signup"].isna().astype(int)
    df["age_at_signup"] = df["age_at_signup"].fillna(
        df.groupby("customer_type")["age_at_signup"].transform("median"))

    df["primary_device"] = df["primary_device"].fillna("Unknown")
    return df


def clean_subscriptions(df):
    df = df.copy()
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    df["auto_renew"] = df["auto_renew"].astype(int)
    # a few cancellations were logged with an end date before the start date
    # (customer changed plan and cancelled in the same month) -> end on the start date
    bad = df["end_date"] < df["start_date"]
    df.loc[bad, "end_date"] = df.loc[bad, "start_date"]
    df["cancellation_reason"] = df["cancellation_reason"].where(df["status"] == "Cancelled")
    df.loc[(df["status"] == "Cancelled") & df["cancellation_reason"].isna(),
           "cancellation_reason"] = "Not provided"
    return df


def clean_transactions(df, subscriptions):
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    # missing payment method -> the customer's usual method
    usual = df.groupby("customer_id")["payment_method"].agg(
        lambda s: s.mode().iat[0] if s.notna().any() else np.nan)
    df["payment_method"] = df["payment_method"].fillna(df["customer_id"].map(usual)).fillna("Unknown")

    # duplicates: same payment recorded twice with a different transaction_id
    # (done after filling payment_method, so copies that differ only by a missing value are caught)
    key = [c for c in df.columns if c not in ("transaction_id", "amount")]
    df = df.sort_values("amount").drop_duplicates(subset=key, keep="first")

    # missing amount -> median paid for the same subscription, else the customer's median
    df["amount"] = (df["amount"]
                    .fillna(df.groupby("subscription_id")["amount"].transform("median"))
                    .fillna(df.groupby("customer_id")["amount"].transform("median")))
    # last resort (customer has a single payment): expected bill from the subscription terms
    months = {"Monthly": 1, "Quarterly": 3, "Annual": 12}
    discount = {"Monthly": 0.0, "Quarterly": 0.05, "Annual": 0.15}
    sub = subscriptions.set_index("subscription_id")
    expected = (sub["list_price"] * sub["contract_type"].map(months)
                * (1 - sub["contract_type"].map(discount))).round(2)
    df["amount"] = df["amount"].fillna(df["subscription_id"].map(expected))
    return df.sort_values(["customer_id", "transaction_date"]).reset_index(drop=True)


def clean_tickets(df):
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["category"] = df["category"].str.strip().str.title()
    df["is_resolved"] = df["is_resolved"].astype(int)
    return df


def clean_usage(df):
    df = df.copy()
    df.loc[df["hours_watched"] < 0, "hours_watched"] = np.nan       # impossible values
    # missing hours -> estimate from the customer's own hours per active day
    per_day = (df["hours_watched"] / df["active_days"].replace(0, np.nan))
    cust_rate = per_day.groupby(df["customer_id"]).transform("median").fillna(per_day.median())
    df["hours_watched"] = df["hours_watched"].fillna((cust_rate * df["active_days"]).round(1))
    return df


def clean_all(raw):
    return {
        "customers": clean_customers(raw["customers"]),
        "subscriptions": clean_subscriptions(raw["subscriptions"]),
        "transactions": clean_transactions(raw["transactions"], raw["subscriptions"]),
        "support_tickets": clean_tickets(raw["support_tickets"]),
        "usage_monthly": clean_usage(raw["usage_monthly"]),
    }


# ---------------------------------------------------------------- validate
def validate(t):
    """Raise an error if any rule is broken. Returns a list of passed checks."""
    c, s, tx, k, u = (t[n] for n in TABLES)
    checks = {
        "customer_id is unique": c["customer_id"].is_unique,
        "gender has only Male/Female": set(c["gender"].unique()) <= {"Male", "Female"},
        "region has no missing values": c["region"].notna().all(),
        "age between 16 and 90": c["age_at_signup"].between(16, 90).all(),
        "no missing primary_device": c["primary_device"].notna().all(),
        "subscription end >= start": ((s["end_date"].isna()) | (s["end_date"] >= s["start_date"])).all(),
        "every subscription has a known customer": s["customer_id"].isin(c["customer_id"]).all(),
        "no duplicate payments": not tx.drop(columns="transaction_id").duplicated().any(),
        "no missing payment amount": tx["amount"].notna().all(),
        "no missing payment method": tx["payment_method"].notna().all(),
        "ticket categories are clean": set(k["category"].unique()) <= {
            "Technical", "Billing", "Account", "Content", "Cancellation"},
        "no negative or missing hours": (u["hours_watched"] >= 0).all(),
        "no dates after the end of data": (k["created_at"] <= REFERENCE_DATE).all()
                                          and (tx["transaction_date"] <= REFERENCE_DATE).all(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Validation failed: {failed}")
    return list(checks)


# ---------------------------------------------------------------- save
def save(t, db_path=DB_PATH, out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    for name, df in t.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
        out = df.copy()
        for col in out.select_dtypes("datetime").columns:
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        out.to_sql(f"clean_{name}", con, if_exists="replace", index=False)
    con.close()


def main():
    raw = load_raw()
    clean = clean_all(raw)
    passed = validate(clean)
    save(clean)

    print("Rows before -> after cleaning:")
    for name in TABLES:
        print(f"  {name:<16} {len(raw[name]):>9,} -> {len(clean[name]):>9,}")
    print(f"\nAll {len(passed)} validation checks passed.")
    print(f"Saved clean CSVs to {OUT_DIR} and clean_* tables to {DB_PATH}")


if __name__ == "__main__":
    main()