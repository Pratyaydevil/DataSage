# Analyst Playbook — Investigating a Revenue Movement
Owner: Business Analytics | Version 1.8

Follow this sequence. Skipping steps is how wrong answers reach a steering committee.

## Step 1 — Size the movement before explaining it
State the absolute change and the percentage change together. A percentage without
an absolute is unactionable; an absolute without a percentage lacks context.

## Step 2 — Find who moved, by contribution not by percentage
Rank slices by their absolute contribution to the total change, not by their own
growth rate. Ranking by percentage promotes small slices that swung on a handful
of orders and buries the large slice that actually moved the number.

## Step 3 — Check it is real before explaining it
Any slice with fewer than 30 orders in either period is not reportable. For slices
above the threshold, test whether the movement exceeds normal variation before
attributing a cause. Revenue is right-skewed, so use a bootstrap interval rather
than assuming normality.

## Step 4 — Decompose the mechanism
Separate the movement into volume (order count), basket (units per order), mix
(shift between product categories) and rate (price within a category). These four
have completely different owners and completely different fixes:

- Volume → demand generation and churn. Owner: Growth.
- Basket → attach rate and bundling. Owner: Sales Ops.
- Mix → product positioning and portfolio. Owner: Product.
- Rate → discounting and list price. Owner: Pricing.

## Step 5 — Check the policy log before claiming a cause
Decomposition is arithmetic, not causation. Before writing a causal sentence,
check whether a known pricing, product or organisational change lands in the same
window. A documented policy change is a far stronger explanation than a
post-hoc story invented to fit the numbers.

## Step 6 — State what you could not rule out
Every analysis has an alternative explanation you did not test. Name it. An
analysis that admits its limits is trusted; one that does not gets audited.
