\# Customer Churn: Findings and Retention Plan



\*\*Audience:\*\* Head of Customer Retention, Marketing, Management

\*\*Data:\*\* 12,000 subscribers of a video-streaming service, January 2021 to December 2025

\*\*Status of the customer base on 31 Dec 2025:\*\* 6,727 active customers, $112.7K monthly recurring revenue (MRR)



\---



\## 1. Executive summary



\- \*\*Churn is our biggest revenue leak.\*\* 44% of all customers we ever acquired have left. In 2025 alone,

&#x20; churned customers took \*\*$29.3K of MRR\*\* with them, about \*\*$351K a year\*\*.

\- \*\*Three things explain most churn:\*\* the \*\*contract type\*\* (monthly customers leave 6x more than annual

&#x20; ones), the \*\*first months\*\* (37% of all cancellations happen in the first 3 months, 55% in the

&#x20; first 6), and \*\*falling engagement\*\* (less viewing, more support tickets, lower satisfaction in the 90 days before leaving).

\- \*\*Two business events caused clear spikes:\*\* the July 2024 price increase and the March-April 2025

&#x20; outage. Both pushed monthly churn from about 2-3% to about 4-4.6% before it returned to normal.

\- \*\*We built a model that ranks every active customer by churn risk for the next 90 days.\*\* Contacting

&#x20; the riskiest 10% reaches \*\*37% of all upcoming churners\*\*, \*\*3.7x more\*\* than contacting a random 10%.

\- \*\*Right now, 673 customers are High risk, worth $10.9K of MRR.\*\* A retention campaign on them is

&#x20; expected to pay for itself (section 5).



\---



\## 2. The problem



The company knew it was losing customers but not \*\*who\*\* was likely to leave or \*\*why\*\*. Without that,

retention offers are sent to everyone (expensive) or to no one (lost revenue).



\*\*Definition used:\*\* a customer has churned when they cancel their subscription. For prediction, the

question is: \*will this active customer cancel in the next 90 days?\*



\---



\## 3. What drives churn



\### 3.1 Contract type is the strongest driver



| Contract | Customers | Churned |

|---|---|---|

| Monthly | 6,465 | \*\*66%\*\* |

| Quarterly | 2,457 | 28% |

| Annual | 3,078 | \*\*10%\*\* |



After 12 months, about half of monthly customers are still with us, compared with about 94% of annual

customers.



!\[Retention by contract](figures/04\_retention\_by\_contract.png)



\### 3.2 The first months are the most dangerous



37% of all cancellations happen in a customer's first 3 months and 55% in the first 6.

Grouped by how long each customer stayed (or has stayed so far):



| Time as a customer | Share who churned |

|---|---|

| 0-3 months | \*\*79%\*\* |

| 3-6 months | 59% |

| 6-12 months | 41% |

| 12-24 months | 37% |

| 24+ months | 17% |



\### 3.3 Who churns most



\- \*\*Students\*\* churn the most (65%), \*\*families\*\* the least (32%). Students on monthly contracts are the

&#x20; riskiest group of all (79%).

\- Customers acquired through \*\*Paid Ads\*\* churn more (49%) than those from \*\*Referrals\*\* (37%).

\- Customers who joined with a \*\*50% welcome discount\*\* or who turned \*\*auto-renew off\*\* churn more.

\- \*\*Region\*\* and \*\*gender\*\* make almost no difference, so they should not be used to target retention.



!\[Churn by segment](figures/02\_churn\_by\_segment.png)



\### 3.4 Warning signs in the last 90 days



| Signal (last 90 days) | Churn rate |

|---|---|

| No support tickets | 40% |

| 3 or more support tickets | \*\*77%\*\* |

| No failed payment | 42% |

| At least one failed payment | \*\*65%\*\* |

| Avg. support satisfaction, customers who left | 3.70 out of 5 |

| Avg. support satisfaction, customers who stayed | 4.02 out of 5 |



Viewing time of customers who later leave \*\*slowly declines for several months\*\* before they cancel,

while customers who stay are stable. A falling usage trend is an early warning we can act on.



!\[Usage before churn](figures/07\_usage\_before\_churn.png)



\### 3.5 Two events caused temporary spikes



!\[Monthly churn trend](figures/01\_monthly\_churn\_trend.png)



\- \*\*Price increase (July 2024):\*\* monthly churn on Standard rose from 2.3% to 4.0% and on Premium from

&#x20; 2.0% to 3.6% in the following quarter. Basic, which did not change price, barely moved.

\- \*\*Service outage (March-April 2025):\*\* support tickets almost quadrupled, resolution time doubled

&#x20; (18h to 42h), satisfaction fell, and monthly churn reached its highest level (4.6%).



\### 3.6 What customers say



Of customers who answered the exit survey, the most common reasons were \*switched to a competitor\*,

\*content\* and \*price\*. 40% did not answer, so the behavioral data above is a more reliable guide.



\---



\## 4. The churn prediction model



\*\*What it does:\*\* gives every active customer a probability of cancelling in the next 90 days, using

their contract, tenure, recent viewing, support contacts and payment history.



\*\*How it was tested fairly:\*\* the model learned from quarterly snapshots of past customers

(2022 to mid-2025) and was then tested on a \*\*later period it had never seen\*\* (Q4 2025). It only uses

information that would have been available at the time of the prediction.



Seven models were compared; \*\*Random Forest\*\* was selected. Results on the unseen test period:



| | Share of upcoming churners reached by contacting the riskiest 10% | vs. random |

|---|---|---|

| Random selection | 10% | 1.0x |

| Simple business rule (monthly + new + tickets) | 33% | 3.3x |

| \*\*Random Forest model\*\* | \*\*37%\*\* | \*\*3.7x\*\* |



!\[Model comparison](figures/10\_model\_comparison.png)



\*\*Important limitation:\*\* churn is partly unpredictable (people change their minds for reasons we

cannot see in the data). Among customers the model flags, roughly 1 in 6 to 1 in 8 will actually

leave. The model is a \*\*ranking tool\*\* to decide \*who to call first\*, not a verdict on a single customer.



\*\*What the model relies on most:\*\* contract type, tenure, recent activity (active days, sessions,

viewing hours), auto-renew, time to the next renewal, age and acquisition channel.



\---



\## 5. Business impact



\*\*Assumptions (to be validated with a pilot):\*\* a retention offer costs \*\*$5\*\* per contacted

customer and keeps \*\*30%\*\* of the churners who receive it; a kept customer is worth \*\*12 months\*\*

of their subscription.



Results of a simulated campaign on the test quarter (6,481 active customers):



| Who we contact | Contacted | Churners reached | Expected net value per quarter |

|---|---|---|---|

| Random 10% | 649 | 34 | \*\*-$1,180\*\* (loses money) |

| Simple rule, top 10% | 649 | 93 | +$2,245 |

| \*\*Model, top 10%\*\* | 649 | 104 | \*\*+$2,698\*\* |

| \*\*Model, top 20%\*\* | 1,297 | 167 | \*\*+$3,171\*\* |



Targeting with the model turns a campaign that loses money into one that pays for itself.

The value grows if the offer is cheaper (e.g. an in-app message) or works better than 30%.



\*\*Current risk list (31 Dec 2025):\*\*



| Risk tier | Customers | MRR |

|---|---|---|

| High (top 10%) | 673 | $10.9K |

| Medium (next 20%) | 1,345 | $22.8K |

| Low | 4,709 | the rest |



All High-risk customers are on \*\*monthly contracts\*\*, and about a third joined less than 3 months ago.



\---



\## 6. Recommendations



| Priority | Action | Why |

|---|---|---|

| 1 | \*\*Run a monthly retention campaign on the model's High tier\*\* (and Medium if budget allows). Use the "main reasons" column in the dashboard to tailor the conversation. | Reaches 3.7x more churners than random outreach |

| 2 | \*\*Move monthly customers to annual plans\*\* with a discount at the right moment (e.g. month 2-3, or after high usage). | Annual customers churn 6x less |

| 3 | \*\*Strengthen onboarding in the first 90 days\*\* (welcome series, content recommendations, check-in after the first month). | 37% of all cancellations happen in the first 3 months |

| 4 | \*\*Fix failed payments fast:\*\* reminders and easy card update, especially for E-Wallet users. | A failed payment raises churn from 42% to 65% |

| 5 | \*\*Treat support quality as a retention lever:\*\* follow up on low satisfaction scores and customers with repeated tickets; have an outage compensation plan. | 3+ tickets: 77% churn; the outage caused the biggest spike |

| 6 | \*\*Plan price changes carefully:\*\* announce early, grandfather loyal customers, offer a downgrade path instead of cancellation. | The 2024 increase nearly doubled churn for a quarter |

| 7 | \*\*Rebalance acquisition\*\* toward referrals and review the 50% welcome promo. | Referral customers stay longer; promo customers leave when it ends |

| 8 | \*\*Create a student offer\*\* (e.g. discounted annual student plan). | Students are the highest-churn segment |



\---



\## 7. How to use the tools



\- \*\*Dashboard\*\* (`python dashboard/app.py`): churn trends, segments, retention curves, and the

&#x20; \*\*at-risk customer list\*\* with reasons and a CSV download for the retention team.

\- \*\*Model refresh:\*\* re-run the pipeline monthly so the risk list reflects the latest behavior.



\## 8. Limitations and next steps



\- The data is \*\*synthetic\*\* (generated to behave like a real subscription business); the method is the

&#x20; same for real data, but the numbers would change.

\- Business-impact figures depend on the offer cost and success rate; a \*\*controlled pilot\*\* (contact half

&#x20; of the High tier, compare with the other half) is the best way to measure the real effect.

\- Next technical steps: track experiments and register the model with \*\*MLflow\*\*, serve predictions

&#x20; through an \*\*API\*\* (FastAPI), and monitor model performance every month.

