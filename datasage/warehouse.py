"""
warehouse.py
------------
Ingest -> clean -> load into DuckDB, then build one wide analytical view.

Why DuckDB instead of Postgres for the analytics layer?
  DuckDB is columnar, runs in-process, needs no server, and the whole warehouse is
  a single file you can commit to a release or bake into a Docker image. That is
  what makes this project deployable on a free-tier host with no managed database.
  (Postgres is still the right answer for the transactional side; see README.)

Why a wide view (fact_sales) instead of joining in every generated query?
  Two reasons. Correctness: the LLM cannot invent a wrong join if there is no join
  to write. Cost: fewer tokens of schema to explain, so SQL accuracy goes up.
"""

import os
from typing import Tuple

import duckdb
import pandas as pd

from . import config
from .clean import (
    CleaningReport,
    clean_customers,
    clean_order_items,
    clean_orders,
    clean_products,
)


def load_raw() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the raw drop zone. CSV and Excel both, because real source systems mix them."""
    customers = pd.read_csv(os.path.join(config.RAW_DIR, "customers.csv"))
    orders = pd.read_csv(os.path.join(config.RAW_DIR, "orders.csv"))
    items = pd.read_csv(os.path.join(config.RAW_DIR, "order_items.csv"))
    products = pd.read_excel(os.path.join(config.RAW_DIR, "products.xlsx"))
    return customers, orders, items, products


def build(db_path: str = None, verbose: bool = True) -> CleaningReport:
    """
    Full build: read raw -> clean -> write DuckDB tables -> create fact_sales view.

    Returns the CleaningReport so the UI can show exactly what was changed.
    """
    db_path = db_path or config.WAREHOUSE_PATH
    report = CleaningReport()

    if verbose:
        print("Reading raw files...")
    customers, orders, items, products = load_raw()

    if verbose:
        print("Cleaning...")
    customers = clean_customers(customers, report)
    orders = clean_orders(orders, report)
    items = clean_order_items(items, report)
    products = clean_products(products, report)

    # Remove any previous build so re-running is idempotent.
    if os.path.exists(db_path):
        os.remove(db_path)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    con = duckdb.connect(db_path)
    # register() exposes a pandas DataFrame to SQL without copying it first.
    con.register("customers_df", customers)
    con.register("orders_df", orders)
    con.register("order_items_df", items)
    con.register("products_df", products)

    con.execute("CREATE TABLE customers AS SELECT * FROM customers_df")
    con.execute("CREATE TABLE orders AS SELECT * FROM orders_df")
    con.execute("CREATE TABLE order_items AS SELECT * FROM order_items_df")
    con.execute("CREATE TABLE products AS SELECT * FROM products_df")

    # ------------------------------------------------------------------
    # fact_sales: one row per order line, already joined to its dimensions.
    #
    # Business rules baked in here (and documented in semantic/docs/):
    #   - cancelled orders are excluded from revenue entirely
    #   - returns stay in, with negative revenue, so net revenue is honest
    #   - rows whose price failed cleaning are excluded from revenue maths
    # ------------------------------------------------------------------
    con.execute(
        """
        CREATE VIEW fact_sales AS
        SELECT
            oi.order_id,
            o.order_date,
            o.order_quarter,
            o.order_month,
            o.channel,
            o.status,
            c.customer_id,
            c.segment,
            c.region,
            c.account_manager,
            p.product_id,
            p.category,
            p.list_price,
            p.unit_cost,
            oi.quantity,
            oi.unit_price,
            oi.discount_pct,
            oi.is_return,
            oi.price_was_outlier,
            oi.line_revenue,
            (oi.unit_price - p.unit_cost) * oi.quantity AS line_gross_profit
        FROM order_items oi
        JOIN orders    o ON oi.order_id   = o.order_id
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN products  p ON oi.product_id = p.product_id
        WHERE o.status = 'completed'          -- rule: cancelled orders are not revenue
          AND oi.price_was_outlier = FALSE    -- rule: unrecoverable prices are excluded
        """
    )

    n = con.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]
    if verbose:
        print(f"Built {db_path}")
        print(f"fact_sales rows: {n:,}")
        print("\nCleaning report:")
        print(report.to_frame().to_string(index=False))
    con.close()
    return report


def connect(db_path: str = None, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """
    Open the warehouse.

    read_only=True by default. Every query the LLM generates runs through a
    read-only connection, so even a prompt injection that produces DROP TABLE
    fails at the connection layer, not just at the regex layer. Defence in depth.
    """
    db_path = db_path or config.WAREHOUSE_PATH
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Warehouse not found at {db_path}. Run: python -m datasage.warehouse"
        )
    return duckdb.connect(db_path, read_only=read_only)


def schema_description(db_path: str = None, con: duckdb.DuckDBPyConnection = None) -> str:
    """
    Produce the compact schema string that goes into the LLM prompt.

    Keep this short. Every token of schema competes with the actual question for
    the model's attention, and a bloated schema measurably lowers SQL accuracy.
    """
    # Accept an existing connection so an uploaded warehouse is described, not
    # the built-in demo one. Only close what we opened ourselves.
    owned = con is None
    con = con or connect(db_path)
    cols = con.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_name = 'fact_sales' ORDER BY ordinal_position"
    ).fetchall()
    if owned:
        con.close()
    lines = [f"  {name} ({dtype})" for name, dtype in cols]
    return "TABLE fact_sales (one row per order line, already joined):\n" + "\n".join(lines)


if __name__ == "__main__":
    build()
