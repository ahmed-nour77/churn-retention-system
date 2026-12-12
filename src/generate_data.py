"""
Synthetic relational dataset generator for the Customer Churn project.

A fictional video-streaming subscription company ("StreamCo") operating in Egypt,
2021-01 to 2025-12. Each customer is simulated month by month: engagement,
billing, support tickets, plan changes and a churn decision whose probability
depends on realistic drivers (contract type, tenure, engagement, failed payments,
support experience, promo ending, a price increase, a service outage, ...).

Afterwards, realistic data-quality problems are injected so the cleaning
phase has real work to do.

Outputs:
    data/raw/*.csv          one CSV per table
    data/churn.db           SQLite database built from sql/schema.sql

Run from the project root:
    python src/generate_data.py
    python src/generate_data.py --customers 30000 --seed 7
"""
import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "churn.db"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"

DATA_START = pd.Period("2021-01", "M")
DATA_END = pd.Period("2025-12", "M")

# ---------------------------------------------------------------- business setup
PLAN_PRICE = {"Basic": 9.99, "Standard": 15.99, "Premium": 22.99}
PLAN_ORDER = ["Basic", "Standard", "Premium"]
PRICE_HIKE_MONTH = pd.Period("2024-07", "M")           # price increase event
PRICE_HIKE = {"Basic": 0.0, "Standard": 2.00, "Premium": 3.00}
OUTAGE_MONTHS = {pd.Period("2025-03", "M"), pd.Period("2025-04", "M")}  # service outage
CONTRACT_MONTHS = {"Monthly": 1, "Quarterly": 3, "Annual": 12}
CONTRACT_DISCOUNT = {"Monthly": 0.0, "Quarterly": 0.05, "Annual": 0.15}

# churn behaviour: most customers decide to leave 3-5 months before they cancel and
# disengage in the meantime (watch much less); a few leave suddenly without warning
CHURN_SCALE, CHURN_SHIFT = 1.0, 0.7
SUDDEN_CHURN = 0.05
INTENT_MONTHS = [3, 4, 4, 5]
INTENT_DECAY = 0.25

REGIONS = ["Cairo", "Giza", "Alexandria", "Delta", "Canal", "Upper Egypt"]
REGION_W = [0.32, 0.18, 0.15, 0.17, 0.08, 0.10]
CHANNELS = ["Organic", "Paid Ads", "Referral", "Social Media", "Partner"]
CHANNEL_W = [0.30, 0.25, 0.15, 0.20, 0.10]
DEVICES = ["Mobile", "Smart TV", "Web", "Tablet"]
DEVICE_W = [0.45, 0.25, 0.20, 0.10]
TYPES = ["Individual", "Family", "Student"]
TYPE_W = [0.60, 0.25, 0.15]
PAY_METHODS = ["Credit Card", "Debit Card", "E-Wallet", "PayPal"]
PAY_W = [0.35, 0.25, 0.25, 0.15]
PAY_FAIL = {"Credit Card": 0.03, "Debit Card": 0.05, "E-Wallet": 0.09, "PayPal": 0.02}

FIRST_M = ["Ahmed", "Mohamed", "Mahmoud", "Omar", "Youssef", "Mostafa", "Karim", "Hassan",
           "Ali", "Khaled", "Amr", "Tarek", "Hossam", "Ibrahim", "Ziad", "Islam", "Adham",
           "Sherif", "Hany", "Mazen"]
FIRST_F = ["Nour", "Mariam", "Salma", "Yasmin", "Fatma", "Aya", "Sara", "Habiba", "Menna",
           "Rana", "Dina", "Heba", "Nada", "Laila", "Farida", "Esraa", "Reem", "Malak",
           "Shahd", "Hana"]
LAST = ["Hassan", "Mahmoud", "Ibrahim", "El-Sayed", "Abdelrahman", "Mostafa", "Fathy",
        "Salem", "Kamal", "Farouk", "Mansour", "Ashraf", "Nabil", "Gamal", "Saber",
        "Shawky", "Ragab", "Helmy", "Zaki", "Badawy"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def price_at(plan, period):
    return PLAN_PRICE[plan] + (PRICE_HIKE[plan] if period >= PRICE_HIKE_MONTH else 0.0)


def rand_day(rng, period, lo=1, hi=28):
    return (period.start_time + pd.Timedelta(days=int(rng.integers(lo - 1, hi)))).strftime("%Y-%m-%d")


class Generator:
    def __init__(self, n_customers, seed):
        self.n = n_customers
        self.rng = np.random.default_rng(seed)
        self.customers, self.subs, self.tx, self.tickets, self.usage = [], [], [], [], []
        self.sub_seq = self.tx_seq = self.ticket_seq = 0

    # ------------------------------------------------------------ id helpers
    def _sub_id(self):
        self.sub_seq += 1
        return f"S{self.sub_seq:06d}"

    def _tx_id(self):
        self.tx_seq += 1
        return f"T{self.tx_seq:07d}"

    def _ticket_id(self):
        self.ticket_seq += 1
        return f"K{self.ticket_seq:06d}"

    # ------------------------------------------------------------ signup months
    def _signup_periods(self):
        months = pd.period_range(DATA_START, DATA_END - 1, freq="M")
        w = np.array([1 + 0.035 * i for i in range(len(months))])       # business growth
        w *= np.array([1.3 if m.month in (12, 1) else 1.0 for m in months])  # holiday bump
        w /= w.sum()
        return self.rng.choice(months, size=self.n, p=w)

    # ------------------------------------------------------------ main loop
    def run(self):
        signups = self._signup_periods()
        for i in range(self.n):
            self._simulate_customer(f"C{i + 1:05d}", signups[i])
        return self._to_frames()

    def _open_sub(self, cid, plan, contract, period, promo_pct, promo_months, auto_renew):
        sub = dict(subscription_id=self._sub_id(), customer_id=cid, plan_type=plan,
                   contract_type=contract, list_price=round(price_at(plan, period), 2),
                   promo_discount_pct=promo_pct, promo_months=promo_months,
                   auto_renew=int(auto_renew), start_date=rand_day(self.rng, period, 1, 1),
                   end_date=None, status="Active", cancellation_reason=None)
        self.subs.append(sub)
        return sub

    def _simulate_customer(self, cid, signup):
        r = self.rng
        # ---------------- static profile
        gender = r.choice(["Male", "Female"])
        name = f"{r.choice(FIRST_M if gender == 'Male' else FIRST_F)} {r.choice(LAST)}"
        ctype = r.choice(TYPES, p=TYPE_W)
        age = int(r.integers(18, 27)) if ctype == "Student" else int(np.clip(r.normal(38, 11), 22, 75))
        signup_date = pd.Timestamp(rand_day(r, signup))
        birth = signup_date - pd.DateOffset(years=age) - pd.Timedelta(days=int(r.integers(0, 365)))
        region = r.choice(REGIONS, p=REGION_W)
        channel = r.choice(CHANNELS, p=CHANNEL_W)
        device = r.choice(DEVICES, p=DEVICE_W)
        pay = r.choice(PAY_METHODS, p=PAY_W)
        self.customers.append(dict(customer_id=cid, full_name=name, gender=gender,
                                   birth_date=birth.strftime("%Y-%m-%d"), region=region,
                                   customer_type=ctype, acquisition_channel=channel,
                                   primary_device=device, signup_date=signup_date.strftime("%Y-%m-%d")))

        plan_w = {"Student": [0.60, 0.35, 0.05], "Individual": [0.35, 0.45, 0.20],
                  "Family": [0.10, 0.40, 0.50]}[ctype]
        plan = r.choice(PLAN_ORDER, p=plan_w)
        contract_w = [0.70, 0.20, 0.10] if ctype == "Student" else [0.52, 0.20, 0.28]
        contract = r.choice(list(CONTRACT_MONTHS), p=contract_w)
        promo_p = 0.45 if channel in ("Paid Ads", "Social Media") else 0.20
        has_promo = r.random() < promo_p
        promo_pct, promo_months = (50.0, 3) if has_promo else (0.0, 0)
        auto_renew = r.random() < (0.65 if pay == "E-Wallet" else 0.85)

        # latent engagement level of this customer (0..1)
        mu = ({"Smart TV": 0.62, "Mobile": 0.50, "Web": 0.45, "Tablet": 0.45}[device]
              + {"Family": 0.08, "Student": -0.05, "Individual": 0.0}[ctype]
              + r.normal(0, 0.15))
        mu = float(np.clip(mu, 0.15, 0.95))
        drift = -0.012 if r.random() < 0.25 else 0.0   # some customers slowly disengage
        e = float(np.clip(mu + r.normal(0, 0.1), 0, 1))

        sub = self._open_sub(cid, plan, contract, signup, promo_pct, promo_months, auto_renew)
        next_bill = 0
        tickets_hist, lowsat_hist = [], []
        downgraded_at = -99
        intent_left, intent_reason = None, None
        period, m = signup, 0

        while period <= DATA_END:
            outage = period in OUTAGE_MONTHS
            hike_window = plan != "Basic" and PRICE_HIKE_MONTH <= period < PRICE_HIKE_MONTH + 3

            # ---------------- engagement & usage
            mu = float(np.clip(mu + drift, 0.02, 0.98))
            e = float(np.clip(0.8 * e + 0.2 * mu + r.normal(0, 0.06) - (0.08 if outage else 0), 0, 1))
            if intent_left is not None:          # decided to leave: disengages
                e *= INTENT_DECAY
            active_days = int(r.binomial(30, np.clip(0.9 * e + 0.05, 0, 1)))
            sessions = int(r.poisson(active_days * (1 + 2 * e)))
            hours = round(float(r.gamma(2.0, 6 * e + 0.5) * (active_days / 15 + 0.2)), 1)
            self.usage.append(dict(customer_id=cid, month=str(period), active_days=active_days,
                                   sessions=sessions, hours_watched=hours))

            # ---------------- billing
            failed = False
            if m == next_bill:
                months = CONTRACT_MONTHS[contract]
                disc = promo_pct / 100 if m < promo_months else 0.0
                amount = round(price_at(plan, period) * (1 - CONTRACT_DISCOUNT[contract]) * (1 - disc) * months, 2)
                day = int(r.integers(1, 25))
                date = (period.start_time + pd.Timedelta(days=day - 1))
                if r.random() < PAY_FAIL[pay]:
                    self.tx.append(dict(transaction_id=self._tx_id(), customer_id=cid,
                                        subscription_id=sub["subscription_id"],
                                        transaction_date=date.strftime("%Y-%m-%d"), amount=amount,
                                        payment_method=pay, status="Failed"))
                    if r.random() < 0.65:   # retry succeeds
                        self.tx.append(dict(transaction_id=self._tx_id(), customer_id=cid,
                                            subscription_id=sub["subscription_id"],
                                            transaction_date=(date + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
                                            amount=amount, payment_method=pay, status="Success"))
                    else:
                        failed = True
                else:
                    self.tx.append(dict(transaction_id=self._tx_id(), customer_id=cid,
                                        subscription_id=sub["subscription_id"],
                                        transaction_date=date.strftime("%Y-%m-%d"), amount=amount,
                                        payment_method=pay, status="Success"))
                next_bill += months

            # ---------------- support tickets
            lam = 0.05 + 0.12 * (1 - e) + (0.40 if intent_left is not None else 0) + (0.40 if failed else 0) + (0.30 if outage else 0) \
                + (0.12 if has_promo and m == promo_months else 0) + (0.10 if hike_window else 0)
            n_t, lowsat = int(r.poisson(lam)), 0
            for _ in range(n_t):
                if failed and r.random() < 0.7:
                    cat = "Billing"
                elif outage and r.random() < 0.7:
                    cat = "Technical"
                else:
                    cat = r.choice(["Technical", "Billing", "Account", "Content"], p=[0.38, 0.27, 0.20, 0.15])
                prio = r.choice(["Low", "Medium", "High"], p=[0.35, 0.45, 0.20])
                res = float(r.lognormal(np.log(14), 0.8)) * (2.2 if outage else 1.0)
                resolved = r.random() < 0.93
                sat = None
                if r.random() > 0.35:   # 35% never answer the survey
                    sat = int(np.clip(round(5 - res / 24 - (0 if resolved else 1.5) + r.normal(0, 0.8)), 1, 5))
                    lowsat += sat <= 2
                self.tickets.append(dict(ticket_id=self._ticket_id(), customer_id=cid,
                                         created_at=rand_day(r, period), category=cat, priority=prio,
                                         resolution_hours=round(res, 1) if resolved else None,
                                         is_resolved=int(resolved), satisfaction_score=sat))
            tickets_hist.append(n_t)
            lowsat_hist.append(lowsat)

            # ---------------- plan change (upgrade / downgrade)
            if m >= 2 and r.random() < 0.012 + (0.03 if hike_window else 0):
                new_plan = None
                idx = PLAN_ORDER.index(plan)
                if (e < 0.4 or hike_window) and idx > 0:
                    new_plan, downgraded_at = PLAN_ORDER[idx - 1], m
                elif e > 0.6 and idx < 2:
                    new_plan = PLAN_ORDER[idx + 1]
                if new_plan:
                    change_date = rand_day(r, period, 10, 20)
                    sub["end_date"], sub["status"] = change_date, "Changed"
                    plan = new_plan
                    sub = self._open_sub(cid, plan, contract, period, 0.0, 0, auto_renew)
                    sub["start_date"] = change_date
                    promo_months = 0
                    next_bill = m + 1

            # ---------------- churn decision
            drivers = {}
            logit = -4.3
            logit += {"Monthly": 0.6, "Quarterly": 0.1, "Annual": -0.5}[contract]
            if contract != "Monthly" and (m + 1) != next_bill:
                logit -= 1.8                       # locked in until term ends
            logit += 0.9 if m < 3 else 0.4 if m < 6 else -0.3 if m > 24 else 0.0
            eng = 2.6 * (0.5 - e)
            logit += eng
            drivers["Content"] = max(eng, 0) + 0.2
            n3 = sum(tickets_hist[-3:])
            tix = 0.35 * min(n3, 3) + (0.6 if sum(lowsat_hist[-3:]) else 0) + (0.35 if outage else 0)
            logit += tix
            drivers["Technical Issues"] = tix
            if failed:
                logit += 1.7
                drivers["Payment Issues"] = 3.0
            price = 0.0
            if has_promo and promo_months <= m < promo_months + 2:
                price += 0.9
            if hike_window:
                price += 0.7
            if ctype == "Student":
                price += 0.35
            logit += price
            drivers["Price"] = price + 0.2
            logit += {"Family": -0.35, "Student": 0.0, "Individual": 0.0}[ctype]
            logit += 0.0 if auto_renew else 0.45
            logit += {"Paid Ads": 0.25, "Referral": -0.30, "Partner": -0.10}.get(channel, 0.0)
            logit += 0.5 if m - downgraded_at <= 3 else 0.0
            logit += 0.25 if period.month == 1 else 0.0
            logit += 0.15 if age < 25 else 0.0
            drivers["Switched to Competitor"] = 0.5
            drivers["Other"] = 0.25

            cancel_now = False
            if intent_left is not None:
                intent_left -= 1
                cancel_now = intent_left <= 0
            elif r.random() < sigmoid(CHURN_SCALE * logit + CHURN_SHIFT):
                keys = list(drivers)
                w = np.array([drivers[k] for k in keys])
                intent_reason = r.choice(keys, p=w / w.sum())
                if failed or r.random() < SUDDEN_CHURN:
                    cancel_now = True
                else:
                    intent_left = int(r.choice(INTENT_MONTHS))

            if cancel_now:
                cancel = rand_day(r, period, 1, 28)
                if r.random() < 0.3:   # some customers contact support before leaving
                    self.tickets.append(dict(ticket_id=self._ticket_id(), customer_id=cid, created_at=cancel,
                                             category="Cancellation", priority="Medium",
                                             resolution_hours=round(float(r.uniform(0.5, 6)), 1),
                                             is_resolved=1, satisfaction_score=None))
                reason = intent_reason if r.random() > 0.4 else None   # 40% skip the exit survey
                sub.update(end_date=cancel, status="Cancelled", cancellation_reason=reason)
                return
            period += 1
            m += 1

    # ------------------------------------------------------------ frames
    def _to_frames(self):
        usage = pd.DataFrame(self.usage)
        usage.insert(0, "usage_id", range(1, len(usage) + 1))
        return {
            "customers": pd.DataFrame(self.customers),
            "subscriptions": pd.DataFrame(self.subs),
            "transactions": pd.DataFrame(self.tx),
            "support_tickets": pd.DataFrame(self.tickets),
            "usage_monthly": usage,
        }


# ---------------------------------------------------------------- dirty data
def inject_quality_issues(t, rng):
    """Add realistic messiness for the cleaning phase (documented in data_dictionary.md)."""
    c = t["customers"]
    idx = c.sample(frac=0.05, random_state=1).index
    c.loc[idx, "gender"] = c.loc[idx, "gender"].map(
        lambda g: rng.choice(["M", "male", " Male"]) if g == "Male" else rng.choice(["F", "female", "FEMALE "]))
    idx = c.sample(frac=0.04, random_state=2).index
    c.loc[idx, "region"] = c.loc[idx, "region"].map(
        lambda x: "Alex" if x == "Alexandria" else rng.choice([x.lower(), x.upper(), f" {x} "]))
    c.loc[c.sample(frac=0.03, random_state=3).index, "birth_date"] = None
    c.loc[c.sample(frac=0.003, random_state=4).index, "birth_date"] = "1900-01-01"
    c.loc[c.sample(frac=0.02, random_state=5).index, "primary_device"] = None

    tx = t["transactions"]
    dup = tx.sample(frac=0.005, random_state=6).copy()
    dup["transaction_id"] = [f"T9{i:06d}" for i in range(len(dup))]
    tx = pd.concat([tx, dup]).sort_values(["customer_id", "transaction_date"]).reset_index(drop=True)
    tx.loc[tx.sample(frac=0.01, random_state=7).index, "payment_method"] = None
    tx.loc[tx.sample(frac=0.002, random_state=8).index, "amount"] = None
    t["transactions"] = tx

    k = t["support_tickets"]
    idx = k.sample(frac=0.03, random_state=9).index
    k.loc[idx, "category"] = k.loc[idx, "category"].str.lower()

    u = t["usage_monthly"]
    u.loc[u.sample(frac=0.01, random_state=10).index, "hours_watched"] = None
    idx = u.sample(frac=0.001, random_state=11).index
    u.loc[idx, "hours_watched"] = -u.loc[idx, "hours_watched"].abs() - 1
    return t


# ---------------------------------------------------------------- save
def save(tables):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(RAW_DIR / f"{name}.csv", index=False)

    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    for name in ["customers", "subscriptions", "transactions", "support_tickets", "usage_monthly"]:
        tables[name].to_sql(name, con, if_exists="append", index=False)
    con.commit()
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Simulating {args.customers:,} customers (seed={args.seed}) ...")
    gen = Generator(args.customers, args.seed)
    tables = gen.run()
    tables = inject_quality_issues(tables, gen.rng)
    save(tables)

    print("\nRows per table:")
    for name, df in tables.items():
        print(f"  {name:<16} {len(df):>9,}")
    subs = tables["subscriptions"]
    churned = subs.loc[subs.status == "Cancelled", "customer_id"].nunique()
    print(f"\nCustomers who churned at some point: {churned:,} "
          f"({churned / args.customers:.1%})")
    print(f"Saved CSVs to {RAW_DIR}")
    print(f"Saved SQLite database to {DB_PATH}")


if __name__ == "__main__":
    main()
