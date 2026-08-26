# Customer Segmentation Policy
Owner: Revenue Operations | Version 2.1 | Effective: 2025-07-01

## Segment definitions
Customers are assigned to exactly one segment at the point of account creation.
Segments are **not** recalculated retroactively, which means a customer that grew
past a threshold keeps its original segment until the annual review in January.

- **Enterprise** — organisations with more than 500 employees, or annual
  contracted value above Rs 50 lakh. Served by a named account manager.
- **SMB** — organisations between 10 and 500 employees. Served by the pooled
  account management team. This is the largest segment by customer count and the
  most price-sensitive.
- **Consumer** — individual buyers and sole traders. No account manager.

## Region assignment
Region is derived from the billing address at signup. Approximately 5% of
customer records have no region on file, usually because the account was created
through a partner integration that does not pass a billing address. These records
are labelled **Unknown**.

Unknown is retained in company-wide totals but must be excluded from any
region-level conclusion, because it is not a geography — it is a data quality
artefact. A "decline in the Unknown region" is a statement about data capture,
not about a market.

## Known caveats
Because segments are frozen at signup, a fast-growing SMB account can carry
Enterprise-scale revenue while still being reported under SMB. This inflates SMB
AOV and makes SMB look more volatile than it is. The January 2026 review moved
41 accounts from SMB to Enterprise.
