"""SQLite analytical warehouse and SQL KPI queries."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def load_to_sqlite(
    clean_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame,
    db_path: Path,
) -> None:
    """Persist cleaned sales and SKU catalog into an indexed SQLite database."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        clean_sales.to_sql("sales", conn, if_exists="replace", index=False)
        sku_catalog.to_sql("sku_catalog", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_sku_date ON sales (sku_id, date);")
        conn.commit()


def run_sql_query(db_path: Path, query: str) -> pd.DataFrame:
    """Execute a read-only SQL query against the SQLite warehouse."""
    with sqlite3.connect(Path(db_path)) as conn:
        return pd.read_sql_query(query, conn)


def get_category_kpis(db_path: Path) -> pd.DataFrame:
    """Compute category-level sales, profit, revenue share, and promo lift via SQL."""
    query = """
    WITH category_totals AS (
        SELECT
            c.category,
            COUNT(DISTINCT c.sku_id) AS sku_count,
            SUM(s.units_sold) AS total_units,
            ROUND(SUM(s.revenue), 2) AS total_revenue,
            ROUND(SUM(s.gross_profit), 2) AS total_profit,
            ROUND(AVG(CASE WHEN s.promo_flag = 1 THEN s.units_sold END), 2) AS avg_daily_units_promo,
            ROUND(AVG(CASE WHEN s.promo_flag = 0 THEN s.units_sold END), 2) AS avg_daily_units_regular
        FROM sales s
        INNER JOIN sku_catalog c
            ON s.sku_id = c.sku_id
        GROUP BY c.category
    )
    SELECT
        category,
        sku_count,
        total_units,
        total_revenue,
        total_profit,
        ROUND(100.0 * total_revenue / SUM(total_revenue) OVER (), 2) AS revenue_share_pct,
        avg_daily_units_promo,
        avg_daily_units_regular
    FROM category_totals
    ORDER BY total_revenue DESC;
    """
    return run_sql_query(db_path, query)


def get_sku_summary_sql(db_path: Path) -> pd.DataFrame:
    """Aggregate per-SKU demand and promotional activity via SQL."""
    query = """
    SELECT
        s.sku_id,
        c.sku_name,
        c.category,
        SUM(s.units_sold) AS total_units,
        ROUND(SUM(s.revenue), 2) AS total_revenue,
        ROUND(AVG(s.units_sold), 3) AS avg_daily_units,
        SUM(CASE WHEN s.units_sold > 0 THEN 1 ELSE 0 END) AS active_days,
        SUM(s.promo_flag) AS promo_days
    FROM sales s
    INNER JOIN sku_catalog c
        ON s.sku_id = c.sku_id
    GROUP BY s.sku_id, c.sku_name, c.category
    ORDER BY total_revenue DESC;
    """
    return run_sql_query(db_path, query)
