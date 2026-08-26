# Data Dictionary — fact_sales
Owner: Data Engineering | Version 3.3

`fact_sales` is the single analytical view. One row per order line, pre-joined to
the customer, order and product dimensions. Analysts should query this view rather
than joining the base tables, because the view already applies the two business
filters below.

## Filters applied inside the view
1. `status = 'completed'` — cancelled orders are removed. Roughly 4% of orders.
2. `price_was_outlier = FALSE` — order lines whose unit price failed the
   data-quality check are removed. These are fat-finger entries (typically a
   price two to three orders of magnitude above the SKU's normal range).

## Columns
- `order_id`, `customer_id`, `product_id` — natural keys.
- `order_date` — parsed date. The source delivers three different formats.
- `order_quarter` — label such as `2026-Q2`. Calendar quarters, not fiscal.
- `order_month` — label such as `2026-04`.
- `segment`, `region`, `account_manager` — customer attributes.
- `category` — product line: Hardware, Software, Services, Accessories.
- `quantity` — units. **Negative for returns.**
- `unit_price` — price actually charged, after discount.
- `list_price`, `unit_cost` — from the product master, before discount.
- `discount_pct` — discount applied to the line, 0 to 1.
- `line_revenue` — `unit_price * quantity`. Pre-computed so no two queries can
  define revenue differently.
- `line_gross_profit` — `(unit_price - unit_cost) * quantity`.

## Fiscal calendar
NorthPeak's fiscal year runs April to March. `order_quarter` is a **calendar**
quarter label. Fiscal Q1 therefore equals calendar Q2. Any report labelled "Q1"
must state which calendar it uses.
