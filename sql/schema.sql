-- =====================================================================
-- Customer Churn Intelligence - Relational Schema (SQLite)
-- =====================================================================
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS usage_monthly;
DROP TABLE IF EXISTS support_tickets;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS customers;

-- One row per customer
CREATE TABLE customers (
    customer_id          TEXT PRIMARY KEY,
    full_name            TEXT,
    gender               TEXT,
    birth_date           TEXT,          -- YYYY-MM-DD
    region               TEXT,
    customer_type        TEXT,          -- Individual / Family / Student
    acquisition_channel  TEXT,
    primary_device       TEXT,
    signup_date          TEXT NOT NULL  -- YYYY-MM-DD
);

-- One row per subscription period (a plan change closes one row and opens another)
CREATE TABLE subscriptions (
    subscription_id      TEXT PRIMARY KEY,
    customer_id          TEXT NOT NULL REFERENCES customers(customer_id),
    plan_type            TEXT NOT NULL,  -- Basic / Standard / Premium
    contract_type        TEXT NOT NULL,  -- Monthly / Quarterly / Annual
    list_price           REAL NOT NULL,  -- monthly list price at start
    promo_discount_pct   REAL NOT NULL,  -- 0 or 50
    promo_months         INTEGER NOT NULL,
    auto_renew           INTEGER NOT NULL, -- 1 / 0
    start_date           TEXT NOT NULL,
    end_date             TEXT,           -- NULL while active
    status               TEXT NOT NULL,  -- Active / Changed / Cancelled
    cancellation_reason  TEXT            -- only for Cancelled, often missing
);

-- One row per payment attempt
CREATE TABLE transactions (
    transaction_id       TEXT PRIMARY KEY,
    customer_id          TEXT NOT NULL REFERENCES customers(customer_id),
    subscription_id      TEXT NOT NULL REFERENCES subscriptions(subscription_id),
    transaction_date     TEXT NOT NULL,
    amount               REAL,
    payment_method       TEXT,
    status               TEXT NOT NULL   -- Success / Failed
);

-- One row per support ticket
CREATE TABLE support_tickets (
    ticket_id            TEXT PRIMARY KEY,
    customer_id          TEXT NOT NULL REFERENCES customers(customer_id),
    created_at           TEXT NOT NULL,
    category             TEXT,           -- Technical / Billing / Account / Content / Cancellation
    priority             TEXT,           -- Low / Medium / High
    resolution_hours     REAL,
    is_resolved          INTEGER,
    satisfaction_score   INTEGER         -- 1..5, often missing (survey not answered)
);

-- One row per customer per active month
CREATE TABLE usage_monthly (
    usage_id             INTEGER PRIMARY KEY,
    customer_id          TEXT NOT NULL REFERENCES customers(customer_id),
    month                TEXT NOT NULL,  -- YYYY-MM
    active_days          INTEGER,
    sessions             INTEGER,
    hours_watched        REAL
);

CREATE INDEX idx_sub_customer   ON subscriptions(customer_id);
CREATE INDEX idx_tx_customer    ON transactions(customer_id);
CREATE INDEX idx_tx_date        ON transactions(transaction_date);
CREATE INDEX idx_ticket_customer ON support_tickets(customer_id);
CREATE INDEX idx_ticket_date    ON support_tickets(created_at);
CREATE INDEX idx_usage_customer ON usage_monthly(customer_id, month);