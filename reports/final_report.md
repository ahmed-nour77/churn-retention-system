# Customer Churn: Findings and Retention Plan

**Audience:** Head of Customer Retention, Marketing, Management
**Data:** 20,000 subscribers of a video-streaming service, January 2021 to December 2025
**Status of the customer base on 31 Dec 2025:** 9,462 active customers, $160.2K monthly recurring revenue (MRR)

---

## 1. Executive summary

- **Churn is our biggest revenue leak.** 53% of all customers we ever acquired have left. In 2025 alone,
  churned customers took **$62.2K of MRR** with them, about **$747K a year**.
- **Customers warn us before they leave.** Most customers who cancel stop using the service
  **3 to 5 months earlier**: their viewing collapses and they contact support more. This gives us a
  window to act, and it is what makes churn predictable.
- **Contract type is the strongest structural driver:** monthly customers churn 5x more than annual ones.
  Students and customers acquired through paid ads are the riskiest segments.
- **Business events hit us with a delay:** the July 2024 price increase and the March-April 2025 outage
  were followed by churn spikes **3-5 months later**. By the time churn shows up in the numbers,
  the customer decided long ago.
- **Our churn model is 95.8% accurate** on a period it had never seen (vs 91.2% for simply assuming
  nobody leaves), and **about 9 in 10 customers it flags really leave**. Contacting the riskiest 10%
  reaches **78% of all upcoming churners**.
- A retention campaign on the model's top 10% is expected to return about **$33K net per quarter**,
  while the same campaign on random customers would lose money (section 5).

---

## 2. The problem

The company knew it was losing customers but not **who** was likely to leave or **why**. Without that,
retention offers are sent to everyone (expensive) or to no one (lost revenue).

**Definition used:** a customer has churned when they cancel their subscription. For prediction, the
question is: *will this active customer cancel in the next 90 days?*

---

## 3. What drives churn

### 3.1 Customers disengage months before they cancel

Average monthly viewing hours of customers who churned, by months before they cancelled,
compared with customers who stayed:

| Months before the end | 6 | 5 | 4 | 3 | 2 | 1 | Churn month |
|---|---|---|---|---|---|---|---|
| Customers who churned | 8.5 | 8.0 | 6.2 | 3.0 | 1.4 | 1.2 | 1.1 |
| Customers who stayed | 8.1 | 8.5 | 8.8 | 8.8 | 9.1 | 9.2 | 9.3 |

In their last 3 months, churned customers are active about **3 days a month** (vs 15 for customers who
stay) and their viewing is down **~86%**.

![Usage before churn](figures/07_usage_before_churn.png)

### 3.2 Support contacts are a strong warning sign

| Support tickets in the last 90 days | Churn rate |
|---|---|
| None | 27% |
| 1 | 59% |
| 2 | 83% |
| 3 or more | **94%** |

A **recent failed payment** also raises churn, from 49% to 79%; some customers simply never fix
their payment (*involuntary churn*).

### 3.3 Contract type is the strongest structural driver

| Contract | Customers | Churned | Still subscribed after 12 months |
|---|---|---|---|
| Monthly | 10,850 | **75%** | 33% |
| Quarterly | 4,023 | 42% | 72% |
| Annual | 5,127 | **15%** | 93% |

![Retention by contract](figures/04_retention_by_contract.png)

### 3.4 Who churns most

- **Students** churn the most (73%), **families** the least (42%). Students on monthly contracts are the
  riskiest group of all (83%); even students churn far less on annual plans (28%).
- Customers acquired through **Paid Ads** churn more (58%) than those from **Referrals** (48%).
- Customers who joined with a **50% welcome discount** or who turned **auto-renew off** churn more.
- **Region** and **gender** make almost no difference, so they should not be used to target retention.

![Churn by segment](figures/02_churn_by_segment.png)

### 3.5 When in the customer lifetime

| Time as a customer | Share who churned |
|---|---|
| 0-3 months | 43% |
| 3-6 months | **73%** |
| 6-12 months | **67%** |
| 12-24 months | 46% |
| 24+ months | 24% |

Risk is highest **between month 3 and month 12**: customers who are disappointed early decide to leave
and cancel a few months later.

### 3.6 Two events caused delayed spikes

![Monthly churn trend](figures/01_monthly_churn_trend.png)

- **Price increase (July 2024):** churn stayed normal for three months, then rose to about 4% a month in
  Nov-Dec 2024. On the Standard plan, monthly churn went from 3.3% before the increase to 4.1% in Oct-Dec.
- **Service outage (March-April 2025):** support tickets tripled (about 1,500 to 4,500 a month),
  resolution time more than doubled (18h to 42h) and satisfaction fell from 4.0 to 3.3. Churn peaked
  four months later, at **4.8% in August 2025**, the highest level in the data.

### 3.7 What customers say

Of customers who answered the exit survey, the most common reasons were *switched to a competitor*,
*content* and *price*. 40% did not answer, so the behavioral data above is a more reliable guide.

---

## 4. The churn prediction model

**What it does:** gives every active customer a probability of cancelling in the next 90 days, using
their contract, tenure, recent viewing, support contacts and payment history.

**How it was tested fairly:** the model learned from quarterly snapshots of past customers
(2022 to mid-2025) and was then tested on a **later period it had never seen** (Q4 2025). It only uses
information that would have been available at the time of the prediction.

Seven models were compared; **XGBoost** was selected on the validation period. Results on the unseen
test period (9,325 active customers, 8.8% of whom churned within 90 days):

| | Accuracy | Customers flagged who really left | Upcoming churners caught |
|---|---|---|---|
| Assume nobody leaves | 91.2% | - | 0% |
| **XGBoost model** | **95.8%** | **89%** | 61% |

ROC-AUC 0.956. If the retention team contacts the **riskiest 10%** of customers instead of using a yes/no
decision, it reaches **78% of all upcoming churners**, about **8x** more than contacting a random 10%,
and far more than a simple business rule (52%).

![Model comparison](figures/10_model_comparison.png)

**What the model relies on most:** recent viewing (last month, active days, usage trend), contract type,
recent support tickets and tenure.

**Limits:** the churners the model misses are mostly customers who decided to leave only days before the
prediction, or who left suddenly (for example after a failed payment), before any warning sign appeared.

---

## 5. Business impact

**Assumptions (to be validated with a pilot):** a retention offer costs **$5** per contacted
customer and keeps **30%** of the churners who receive it; a kept customer is worth **12 months**
of their subscription.

Results of a simulated campaign on the test quarter (9,325 active customers):

| Who we contact | Contacted | Churners reached | Expected net value per quarter |
|---|---|---|---|
| Random 10% | 933 | 79 | **-$27** (no gain) |
| Simple rule, top 10% | 933 | 425 | +$21,204 |
| **Model, top 10%** | 933 | 644 | **+$33,036** |
| **Model, top 20%** | 1,865 | 742 | **+$34,169** |

Targeting with the model turns a campaign that does not pay into one worth about **$33K per quarter**.
Going from the top 10% to the top 20% adds little extra value, so the top 10% is the efficient choice.

**Current risk list (31 Dec 2025):**

| Risk tier | Customers |
|---|---|
| High (top 10%) | 947 |
| Medium (next 20%) | 1,892 |
| Low | 6,623 |

---

## 6. Recommendations

| Priority | Action | Why |
|---|---|---|
| 1 | **Run a monthly retention campaign on the model's High tier** (Medium if budget allows). Use the "main reasons" column in the dashboard to tailor the conversation. | Reaches 78% of upcoming churners with 10% of the effort |
| 2 | **React to usage drops immediately** (e.g. an alert when a customer's viewing falls by half). | Customers disengage 3-5 months before cancelling: there is time to win them back |
| 3 | **Move monthly customers to annual plans** with a discount at the right moment (e.g. month 2-3, or after high usage). | Annual customers churn 5x less |
| 4 | **Treat support contacts as a retention signal:** follow up personally with customers who open 2+ tickets in a quarter. | 3+ tickets: 94% churn |
| 5 | **Fix failed payments fast:** reminders and easy card update, especially for E-Wallet users. | A failed payment raises churn from 49% to 79% |
| 6 | **Plan for the delayed effect of incidents and price changes:** reach out and compensate right after an outage; announce price changes early and offer a downgrade path. | Both events caused churn spikes 3-5 months later |
| 7 | **Rebalance acquisition** toward referrals and review the 50% welcome promo. | Referral customers stay longer; promo customers leave more |
| 8 | **Create a student offer** (e.g. discounted annual student plan). | Students are the highest-churn segment |

---

## 7. How to use the tools

- **Dashboard** (`python dashboard/app.py`): churn trends, segments, retention curves, and the
  **at-risk customer list** with reasons and a CSV download for the retention team.
- **Prediction API** (`python -m uvicorn api.main:app`): risk of any active customer or of new
  customer data, for other systems (CRM, apps).
- **Model refresh:** re-run the pipeline monthly; every run is tracked in MLflow and the chosen model
  is registered as `churn-model@champion`.

## 8. Limitations and next steps

- The data is **synthetic** (generated to behave like a real subscription business); the method is the
  same for real data, but the numbers would change. For reference, the same kind of models reach about
  80% accuracy on the public IBM Telco churn dataset, which has no usage history.
- Business-impact figures depend on the offer cost and success rate; a **controlled pilot** (contact half
  of the High tier, compare with the other half) is the best way to measure the real effect.
- Next steps: monitor model performance every month and retrain when it drops.
