# Metric Definitions — NorthPeak Retail Analytics Standard
Owner: Finance Analytics | Version 4.2 | Last reviewed: 2026-04-14

## Net Revenue
Net Revenue is the sum of line revenue across all **completed** orders, where line
revenue is the discounted unit price multiplied by quantity. Returns carry a
negative quantity in the source system and therefore subtract from Net Revenue.
This is the figure quoted in the monthly business review.

Cancelled orders are excluded entirely. This is the single most common source of
disagreement between the Sales dashboard (which reports gross bookings, including
cancellations) and the Finance dashboard (which reports Net Revenue). If the two
differ by roughly 4%, cancellations are the reason.

## Gross Profit and Gross Margin
Gross Profit is (discounted unit price − standard unit cost) × quantity. It uses
the **standard cost** held in the product master, not actual landed cost, so it
will not tie exactly to the statutory accounts. Gross Margin % is Gross Profit
divided by Net Revenue.

## Average Order Value (AOV)
AOV is Net Revenue divided by the count of distinct completed orders. AOV is a
ratio and is therefore **non-additive**: you cannot average AOVs across regions
to get a company AOV. Always recompute it from the underlying numerator and
denominator for the exact grouping you need.

## Active Customers
A customer is Active in a period if they placed at least one completed order in
that period. This count is period-dependent and must never be summed across
periods: a customer active in all four quarters contributes 1 to the annual count
but 4 to the sum of quarterly counts.

## Average Discount Rate
The revenue-weighted discount rate: total discount value divided by total list
value. It is deliberately weighted rather than a simple average of the discount
column, because an unweighted average lets a single-unit Accessories order move
the number as much as a fifty-unit Hardware order.

## Return Rate
The share of order lines flagged as returns. The source system does not have a
returns table; a return is recorded as a negative quantity on the original line.
Any analysis that filters out negative quantities will silently overstate revenue.
