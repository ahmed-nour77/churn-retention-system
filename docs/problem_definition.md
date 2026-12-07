# Problem Definition

## Business Context
A subscription-based company is losing customers and does not know who is likely to leave or why.

## Churn Definition
A customer is considered churned if they cancel their subscription or do not renew within 30 days after it expires.

## Snapshot Date
All features are built using data before the snapshot date only. Churn is measured in the 90 days after it. This prevents data leakage.

## Business Questions
1. Which customer segments have the highest churn rate?
2. Which subscription types and contract lengths churn the most?
3. Do support tickets and complaints relate to churn?
4. How does churn change over time?
5. Which current customers are at the highest risk of leaving?

## Success Metrics
- Model: Recall and PR-AUC on the churn class, because churn data is usually imbalanced.
- Business: reduce churn by targeting high-risk customers with retention offers.

## Stakeholders
- Retention team
- Marketing team
- Management
