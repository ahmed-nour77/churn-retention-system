"""
Data layer for the dashboard: loads everything once and offers small functions the
callbacks call with the current filters. Pure pandas, no Dash, so it can be tested alone:
    python dashboard/datastore.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "churn.db"
OUT = ROOT / "outputs"
SCORING = ROOT / "data" / "processed" / "model" / "scoring.csv"
END = pd.Timestamp("2025-12-31")
EVENTS = [("2024-07-01", "2024-09-30", "Price increase"), ("2025-03-01", "2025-04-30", "Service outage")]
FILTER_COLS = ["customer_type", "region", "acquisition_channel", "contract_type", "plan_type"]


# ---------------------------------------------------------------- load once
def _read(con, table):
    return pd.read_sql(f"SELECT * FROM {table}", con)


def load():
    con = sqlite3.connect(DB_PATH)
    cust = _read(con, "clean_customers")
    subs = _read(con, "clean_subscriptions")
    usage = pd.read_sql("SELECT customer_id, month FROM clean_usage_monthly", con)
    con.close()

    for c in ["signup_date"]:
        cust[c] = pd.to_datetime(cust[c])
    subs["start_date"] = pd.to_datetime(subs["start_date"])
    subs["end_date"] = pd.to_datetime(subs["end_date"])
    subs = subs.sort_values(["customer_id", "start_date", "subscription_id"])
    latest = subs.groupby("customer_id").tail(1).set_index("customer_id")

    c = cust.set_index("customer_id")
    c["churned"] = (latest["status"] == "Cancelled").astype(int)
    c["churn_date"] = latest["end_date"].where(c["churned"] == 1)
    c["churn_month"] = c["churn_date"].dt.to_period("M").astype(str).where(c["churned"] == 1)
    c["tenure_months"] = ((c["churn_date"].fillna(END) - c["signup_date"]).dt.days / 30.44).clip(lower=0)
    c["contract_type"] = latest["contract_type"]
    c["plan_type"] = latest["plan_type"]
    c["monthly_price"] = latest["list_price"]
    c["cancellation_reason"] = latest["cancellation_reason"]
    c = c.reset_index()

    preds = load_predictions(c)
    comparison = pd.read_csv(OUT / "model_comparison.csv") if (OUT / "model_comparison.csv").exists() else None
    importance = pd.read_csv(OUT / "feature_importance.csv") if (OUT / "feature_importance.csv").exists() else None
    return {"customers": c, "usage": usage, "predictions": preds,
            "comparison": comparison, "importance": importance}


def risk_reasons(r):
    """Plain-language flags that explain WHY a customer is risky (for the retention team)."""
    flags = []
    if r["contract_type"] == "Monthly":
        flags.append("Monthly contract")
    if r["tenure_months"] < 3:
        flags.append("New customer")
    if r["usage_trend"] < 0.7:
        flags.append("Usage dropping")
    if r["hours_3m"] < 3:
        flags.append("Very low usage")
    if r["tickets_90d"] >= 2:
        flags.append("Several tickets")
    if r["failed_payments_90d"] > 0:
        flags.append("Failed payment")
    if 0 <= r["months_since_promo_end"] <= 2:
        flags.append("Promo just ended")
    if r["auto_renew"] == 0:
        flags.append("Auto-renew off")
    if r["contract_type"] != "Monthly" and r["months_to_renewal"] <= 1:
        flags.append("Renewal due")
    return ", ".join(flags[:3]) if flags else "-"


def load_predictions(cust):
    path = OUT / "predictions.csv"
    if not path.exists() or not SCORING.exists():
        return None
    p = pd.read_csv(path)
    feats = pd.read_csv(SCORING)
    keep = ["customer_id", "contract_type", "plan_type", "tenure_months", "monthly_price", "hours_3m",
            "usage_trend", "tickets_90d", "failed_payments_90d", "months_since_promo_end", "auto_renew",
            "months_to_renewal"]
    p = p.merge(feats[keep], on="customer_id", how="left")
    p = p.merge(cust[["customer_id", "full_name", "customer_type", "region", "acquisition_channel"]],
                on="customer_id", how="left")
    p["reasons"] = p.apply(risk_reasons, axis=1)
    return p.sort_values("churn_probability", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- helpers used by callbacks
def apply_filters(df, filters):
    """filters: dict column -> list of selected values (empty / None = no filter)."""
    m = pd.Series(True, index=df.index)
    for col, values in (filters or {}).items():
        if values:
            m &= df[col].isin(values)
    return df[m]


def kpis(c, usage):
    active_now = int((c["churned"] == 0).sum())
    last = monthly_trend(c, usage).iloc[-1]
    return {"customers": len(c), "active": active_now, "churned": int(c["churned"].sum()),
            "churn_rate": c["churned"].mean() if len(c) else 0,
            "last_month": last["month"], "last_month_rate": last["rate"],
            "active_mrr": c.loc[c["churned"] == 0, "monthly_price"].sum()}


def monthly_trend(c, usage, start="2022-01"):
    ids = set(c["customer_id"])
    active = usage[usage["customer_id"].isin(ids)].groupby("month").size()
    churned = c.loc[c["churned"] == 1].groupby("churn_month").size()
    t = pd.DataFrame({"active": active, "churned": churned}).fillna(0)
    t = t[t.index >= start]
    t["rate"] = np.where(t["active"] > 0, t["churned"] / t["active"], 0)
    return t.reset_index(names="month")


def churn_by(c, col):
    g = c.groupby(col, observed=True)["churned"].agg(rate="mean", customers="size", churned="sum")
    return g.sort_values("rate").reset_index()


def heatmap(c, rows="customer_type", cols="contract_type"):
    order = {"contract_type": ["Monthly", "Quarterly", "Annual"], "plan_type": ["Basic", "Standard", "Premium"]}
    t = c.pivot_table(index=rows, columns=cols, values="churned", aggfunc="mean")
    return t[[x for x in order.get(cols, t.columns) if x in t.columns]]


def kaplan_meier(c, group_col, max_t=48):
    curves = []
    for g, sub in c.groupby(group_col, observed=True):
        d = np.floor(sub["tenure_months"]).astype(int).values
        e = sub["churned"].values
        s = 1.0
        for t_ in range(max_t + 1):
            at_risk = (d >= t_).sum()
            if at_risk == 0:
                break
            s *= 1 - ((d == t_) & (e == 1)).sum() / at_risk
            curves.append({"group": g, "month": t_, "retained": s})
    return pd.DataFrame(curves)


def tenure_buckets(c):
    b = pd.cut(c["tenure_months"], [-0.1, 3, 6, 12, 24, 1000], labels=["0-3", "3-6", "6-12", "12-24", "24+"])
    return c.groupby(b, observed=True)["churned"].agg(rate="mean", customers="size").reset_index(names="tenure")


def reasons(c):
    r = c.loc[c["churned"] == 1, "cancellation_reason"].fillna("Not provided").value_counts()
    return r.rename_axis("reason").reset_index(name="customers")


if __name__ == "__main__":
    d = load()
    c = d["customers"]
    print("customers:", c.shape, "| predictions:", None if d["predictions"] is None else d["predictions"].shape)
    print(kpis(c, d["usage"]))
    print(monthly_trend(c, d["usage"]).tail(3))
    print(churn_by(c, "contract_type"))
    print(heatmap(c).round(2))
    print(kaplan_meier(c, "contract_type").groupby("group").tail(1))
    print(tenure_buckets(c))
    print(reasons(c))
    f = apply_filters(c, {"customer_type": ["Student"], "region": []})
    print("Students:", len(f), f["churned"].mean().round(3))
    if d["predictions"] is not None:
        print(d["predictions"][["customer_id", "full_name", "churn_probability", "risk_tier", "reasons"]].head(8))