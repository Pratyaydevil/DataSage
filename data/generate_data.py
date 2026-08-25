"""
generate_data.py
----------------
Creates the synthetic "NorthPeak Retail" dataset that DataSage analyses.

Why synthetic and not a Kaggle CSV?
  Because we need to PLANT a known root cause. If we know the true answer, we can
  check whether the decomposition engine recovers it. That turns a demo into an
  experiment you can defend in an interview.

Planted story (this is the ground truth the engine must rediscover):
  In 2026-Q2 the SMB segment in the West region loses revenue for THREE reasons:
    1. VOLUME  -> order count falls (a churn spike after a pricing change)
    2. PRICE   -> average discount rises (sales team defends renewals with discounts)
    3. MIX     -> demand shifts from high-ticket Hardware to cheap Accessories
  All other segment/region combinations keep growing mildly, so the engine has to
  isolate one cell rather than describe a company-wide slump.

The data is written out DIRTY on purpose (duplicates, mixed date formats, currency
strings, casing chaos, nulls, negative quantities) so the cleaning stage has real work.

Run:  python data/generate_data.py
"""

import os                                  # for building file paths
import random                              # for reproducible random choices
from datetime import date, timedelta       # for generating order dates

import numpy as np                         # for fast random number draws
import pandas as pd                        # for building and writing the tables

# A fixed seed means every run produces the identical dataset.
# Reproducibility matters: your eval scores are meaningless if the data changes.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Where the raw (dirty) files get written.
HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "raw")

# ----------------------------------------------------------------------------
# Reference dimensions
# ----------------------------------------------------------------------------
SEGMENTS = ["Enterprise", "SMB", "Consumer"]
REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["Direct", "Partner", "Online"]

# category -> (base unit price, cost ratio). Hardware is the high-ticket line.
CATEGORIES = {
    "Hardware": (42000.0, 0.62),
    "Software": (18000.0, 0.30),
    "Services": (12000.0, 0.55),
    "Accessories": (2500.0, 0.58),
}

# The analysis window: four quarters so we can compare Q2-2026 against Q1-2026.
START_DATE = date(2025, 7, 1)
END_DATE = date(2026, 6, 30)

# The cell where we plant the decline.
TARGET_SEGMENT = "SMB"
TARGET_REGION = "West"
DECLINE_QUARTER_START = date(2026, 4, 1)  # start of 2026-Q2


def quarter_of(d: date) -> str:
    """Return a label like '2026-Q2' for any date. Used to plant quarter effects."""
    q = (d.month - 1) // 3 + 1             # months 1-3 -> Q1, 4-6 -> Q2, etc.
    return f"{d.year}-Q{q}"


def build_customers(n=1200) -> pd.DataFrame:
    """Create the customer dimension table."""
    rows = []
    for i in range(1, n + 1):
        # Weighted segments: most real businesses have a long tail of small accounts.
        segment = np.random.choice(SEGMENTS, p=[0.18, 0.42, 0.40])
        region = np.random.choice(REGIONS, p=[0.26, 0.24, 0.22, 0.28])
        signup = START_DATE - timedelta(days=int(np.random.randint(30, 900)))
        rows.append(
            {
                "customer_id": f"C{i:05d}",
                "customer_name": f"Account {i:05d}",
                "segment": segment,
                "region": region,
                "signup_date": signup.isoformat(),
                "account_manager": f"AM{np.random.randint(1, 26):02d}",
            }
        )
    return pd.DataFrame(rows)


def build_products(n=180) -> pd.DataFrame:
    """Create the product dimension table."""
    rows = []
    cat_names = list(CATEGORIES.keys())
    for i in range(1, n + 1):
        category = cat_names[i % len(cat_names)]        # even spread across categories
        base_price, cost_ratio = CATEGORIES[category]
        # Jitter each SKU's price so the catalogue is not artificially uniform.
        price = round(base_price * np.random.uniform(0.75, 1.35), 2)
        rows.append(
            {
                "product_id": f"P{i:04d}",
                "product_name": f"{category} SKU {i:04d}",
                "category": category,
                "list_price": price,
                "unit_cost": round(price * cost_ratio, 2),
            }
        )
    return pd.DataFrame(rows)


def _order_probability(cust_segment, cust_region, d) -> float:
    """
    How likely is this customer to place an order on this day?

    This is where the VOLUME effect is planted: in the target cell, from Q2-2026,
    the ordering rate drops by ~35%.
    """
    base = 0.055                                        # baseline daily order rate
    if cust_segment == "Enterprise":
        base *= 1.5                                     # big accounts buy more often
    if cust_segment == "Consumer":
        base *= 0.8
    # Mild company-wide growth so the target cell's fall stands out against a rising tide.
    months_elapsed = (d.year - START_DATE.year) * 12 + (d.month - START_DATE.month)
    base *= (1 + 0.011 * months_elapsed)
    # PLANTED VOLUME EFFECT
    if (
        cust_segment == TARGET_SEGMENT
        and cust_region == TARGET_REGION
        and d >= DECLINE_QUARTER_START
    ):
        base *= 0.65                                    # 35% fewer orders
    return base


def _discount_for(cust_segment, cust_region, d) -> float:
    """
    Discount percentage applied to a line item.

    This is where the PRICE effect is planted: discounts in the target cell jump
    from a ~6% average to a ~19% average in Q2-2026.
    """
    if (
        cust_segment == TARGET_SEGMENT
        and cust_region == TARGET_REGION
        and d >= DECLINE_QUARTER_START
    ):
        return float(np.clip(np.random.normal(0.19, 0.05), 0.0, 0.45))
    return float(np.clip(np.random.normal(0.06, 0.04), 0.0, 0.35))


def _pick_category(cust_segment, cust_region, d) -> str:
    """
    Choose which product category the customer buys.

    This is where the MIX effect is planted: the target cell shifts away from
    Hardware (expensive) toward Accessories (cheap).
    """
    if (
        cust_segment == TARGET_SEGMENT
        and cust_region == TARGET_REGION
        and d >= DECLINE_QUARTER_START
    ):
        probs = [0.10, 0.22, 0.18, 0.50]                # Accessories-heavy
    else:
        probs = [0.30, 0.26, 0.20, 0.24]                # normal mix
    return str(np.random.choice(list(CATEGORIES.keys()), p=probs))


def build_orders(customers: pd.DataFrame, products: pd.DataFrame):
    """Walk every day in the window and decide who ordered what. Returns (orders, items)."""
    orders, items = [], []
    order_seq = 0

    # Index products by category once, so we can sample quickly inside the loop.
    products_by_cat = {c: g["product_id"].tolist() for c, g in products.groupby("category")}
    price_lookup = products.set_index("product_id")["list_price"].to_dict()

    day = START_DATE
    while day <= END_DATE:
        for cust in customers.itertuples(index=False):
            if np.random.random() >= _order_probability(cust.segment, cust.region, day):
                continue                                # no order from this customer today

            order_seq += 1
            order_id = f"O{order_seq:07d}"
            # ~4% of orders get cancelled; a real KPI must exclude these.
            status = "cancelled" if np.random.random() < 0.04 else "completed"
            orders.append(
                {
                    "order_id": order_id,
                    "customer_id": cust.customer_id,
                    "order_date": day.isoformat(),
                    "channel": str(np.random.choice(CHANNELS, p=[0.34, 0.26, 0.40])),
                    "status": status,
                }
            )

            # Each order carries 1-3 line items.
            for _ in range(int(np.random.randint(1, 4))):
                category = _pick_category(cust.segment, cust.region, day)
                product_id = str(np.random.choice(products_by_cat[category]))
                qty = int(np.random.choice([1, 1, 1, 2, 2, 3, 5]))
                discount = _discount_for(cust.segment, cust.region, day)
                unit_price = price_lookup[product_id] * (1 - discount)
                items.append(
                    {
                        "order_id": order_id,
                        "product_id": product_id,
                        "quantity": qty,
                        "unit_price": round(unit_price, 2),
                        "discount_pct": round(discount, 4),
                    }
                )
        day += timedelta(days=1)

    return pd.DataFrame(orders), pd.DataFrame(items)


def dirty_it_up(customers, products, orders, items):
    """
    Deliberately corrupt the clean tables so the cleaning stage has real work to do.

    Every corruption below maps to a specific cleaning rule in datasage/clean.py.
    If you add a corruption here, add the matching fix there.
    """
    # 1. Casing and whitespace chaos in categorical columns.
    noisy_segment = customers["segment"].copy()
    idx = customers.sample(frac=0.18, random_state=1).index
    noisy_segment.loc[idx] = noisy_segment.loc[idx].str.lower()
    idx2 = customers.sample(frac=0.08, random_state=2).index
    noisy_segment.loc[idx2] = "  " + noisy_segment.loc[idx2].astype(str) + " "
    customers["segment"] = noisy_segment

    # 2. Missing regions (the classic "sales rep never filled the field" problem).
    miss_idx = customers.sample(frac=0.05, random_state=3).index
    customers.loc[miss_idx, "region"] = np.nan

    # 3. Mixed date formats in order_date: ISO, DD/MM/YYYY and DD-Mon-YYYY all present.
    dt = pd.to_datetime(orders["order_date"])
    fmt_pick = np.random.RandomState(4).choice([0, 1, 2], size=len(orders), p=[0.7, 0.2, 0.1])
    formatted = np.where(
        fmt_pick == 0,
        dt.dt.strftime("%Y-%m-%d"),
        np.where(fmt_pick == 1, dt.dt.strftime("%d/%m/%Y"), dt.dt.strftime("%d-%b-%Y")),
    )
    orders["order_date"] = formatted

    # 4. Currency strings with symbols and thousands separators.
    items["unit_price"] = items["unit_price"].map(lambda v: f"Rs {v:,.2f}")

    # 5. Duplicate rows (double-loaded batch file).
    dupes = orders.sample(frac=0.02, random_state=5)
    orders = pd.concat([orders, dupes], ignore_index=True)

    # 6. Negative quantities used as an informal "return" marker.
    ret_idx = items.sample(frac=0.015, random_state=6).index
    items.loc[ret_idx, "quantity"] = -items.loc[ret_idx, "quantity"]

    # 7. A few absurd price outliers (fat-finger data entry).
    out_idx = items.sample(frac=0.002, random_state=7).index
    items.loc[out_idx, "unit_price"] = "Rs 9,999,999.00"

    # 8. Nulls in discount_pct.
    dnull = items.sample(frac=0.03, random_state=8).index
    items.loc[dnull, "discount_pct"] = np.nan

    return customers, products, orders, items


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    print("Generating customers...")
    customers = build_customers()
    print("Generating products...")
    products = build_products()
    print("Generating orders (this walks 365 days x 1200 customers, ~20s)...")
    orders, items = build_orders(customers, products)
    print(f"  -> {len(orders):,} orders, {len(items):,} line items")

    print("Injecting realistic data quality problems...")
    customers, products, orders, items = dirty_it_up(customers, products, orders, items)

    # Write two formats on purpose: the ingest layer must handle both CSV and Excel.
    customers.to_csv(os.path.join(RAW_DIR, "customers.csv"), index=False)
    orders.to_csv(os.path.join(RAW_DIR, "orders.csv"), index=False)
    items.to_csv(os.path.join(RAW_DIR, "order_items.csv"), index=False)
    products.to_excel(os.path.join(RAW_DIR, "products.xlsx"), index=False)

    print(f"Wrote raw files to {RAW_DIR}")


if __name__ == "__main__":
    main()
