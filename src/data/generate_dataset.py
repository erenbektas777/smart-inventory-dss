"""Reproducible synthetic retail and quick-commerce dataset generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES: list[dict] = [
    {
        "name": "Fresh & Dairy",
        "price_range": (25.0, 120.0),
        "margin_range": (0.22, 0.35),
        "holding_rate": 0.32,
        "penalty_rate": 0.45,
        "lead_time": (1.5, 0.5),
        "shelf_life": 7,
        "items": [
            "Organic Whole Milk 1L",
            "Greek Yogurt 500g",
            "Free-Range Eggs 10pk",
            "Sourdough Bread 400g",
            "Fresh Mozzarella 250g",
            "Avocado Hass 2pk",
            "Baby Spinach 200g",
            "Cold-Pressed Orange Juice 1L",
            "Atlantic Salmon Fillet 300g",
            "Artisan Butter 250g",
        ],
    },
    {
        "name": "Beverages",
        "price_range": (18.0, 95.0),
        "margin_range": (0.28, 0.42),
        "holding_rate": 0.22,
        "penalty_rate": 0.35,
        "lead_time": (2.5, 0.8),
        "shelf_life": 180,
        "items": [
            "Sparkling Mineral Water 6pk",
            "Cold Brew Coffee 250ml",
            "Sugar-Free Cola 1.5L",
            "Matcha Green Tea 12pk",
            "Oat Milk Barista 1L",
            "Electrolyte Sports Drink 500ml",
            "Kombucha Ginger 330ml",
            "Specialty Roast Beans 500g",
            "Tonic Water 4pk",
            "Almond Milk Unsweetened 1L",
        ],
    },
    {
        "name": "Pantry Staples",
        "price_range": (30.0, 180.0),
        "margin_range": (0.25, 0.38),
        "holding_rate": 0.18,
        "penalty_rate": 0.30,
        "lead_time": (3.5, 1.0),
        "shelf_life": 365,
        "items": [
            "Extra Virgin Olive Oil 1L",
            "Jasmine Rice 2kg",
            "Whole Wheat Pasta 500g",
            "Red Lentils 1kg",
            "Crushed Tomatoes 400g",
            "Chickpeas Organic 800g",
            "Raw Flower Honey 450g",
            "Sea Salt Grinder 200g",
            "Peanut Butter Crunchy 350g",
            "Rolled Oats 1kg",
        ],
    },
    {
        "name": "Snacks & Confectionery",
        "price_range": (20.0, 110.0),
        "margin_range": (0.32, 0.48),
        "holding_rate": 0.20,
        "penalty_rate": 0.32,
        "lead_time": (3.0, 0.9),
        "shelf_life": 240,
        "items": [
            "Dark Chocolate 70% 100g",
            "Roasted Almonds 200g",
            "Sea Salt Kettle Chips 150g",
            "Protein Bar Hazelnut 60g",
            "Dried Mango Slices 150g",
            "Salted Pretzels 200g",
            "Pistachio Kernel Pack 180g",
            "Rice Cakes Multigrain 130g",
            "Gummy Bears Classic 180g",
            "Trail Mix Energy 250g",
        ],
    },
    {
        "name": "Personal Care & Household",
        "price_range": (45.0, 260.0),
        "margin_range": (0.35, 0.52),
        "holding_rate": 0.15,
        "penalty_rate": 0.28,
        "lead_time": (4.5, 1.2),
        "shelf_life": 730,
        "items": [
            "Liquid Laundry Detergent 2L",
            "Bamboo Toilet Paper 12pk",
            "Dishwasher Pods 30pk",
            "Herbal Shampoo 400ml",
            "Sensitive Body Wash 500ml",
            "Paper Towels Mega 4pk",
            "Multipurpose Surface Cleaner 750ml",
            "Fluoride Toothpaste 100ml",
            "Hand Sanitizer Gel 250ml",
            "Moisturizing Hand Soap 500ml",
        ],
    },
]


def _build_sku_catalog(n_skus: int, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Build SKU catalog with Pareto demand weights and volatility archetypes."""
    rows: list[dict] = []
    # Pareto-like revenue potential across SKUs (top ~20% drive ~80% of revenue)
    ranks = np.arange(1, n_skus + 1)
    pareto_weights = 1.0 / np.power(ranks, 1.35)
    pareto_weights = pareto_weights / pareto_weights.sum()

    # Shuffle rank assignment across categories while keeping deterministic seed
    rank_order = rng.permutation(n_skus)
    archetypes = ["X", "Y", "Z"]

    sku_base_units = np.zeros(n_skus)
    sku_archetypes: list[str] = []

    idx = 0
    for cat in CATEGORIES:
        for item_name in cat["items"]:
            if idx >= n_skus:
                break
            sku_id = f"SKU-{1001 + idx}"
            unit_price = round(float(rng.uniform(*cat["price_range"])), 2)
            margin = float(rng.uniform(*cat["margin_range"]))
            unit_cost = round(unit_price * (1.0 - margin), 2)

            # Target daily revenue proportional to Pareto weight
            target_daily_rev = 65000.0 * pareto_weights[rank_order[idx]]
            base_units = max(1.2, target_daily_rev / unit_price)
            sku_base_units[idx] = base_units

            # Distribute X, Y, Z across revenue tiers so the 3x3 matrix is well populated
            archetype = archetypes[(idx + rank_order[idx]) % 3]
            sku_archetypes.append(archetype)

            rows.append(
                {
                    "sku_id": sku_id,
                    "sku_name": item_name,
                    "category": cat["name"],
                    "unit_price": unit_price,
                    "unit_cost": unit_cost,
                    "holding_cost_rate": cat["holding_rate"],
                    "stockout_penalty_rate": cat["penalty_rate"],
                    "lead_time_mean_days": cat["lead_time"][0],
                    "lead_time_std_days": cat["lead_time"][1],
                    "shelf_life_days": cat["shelf_life"],
                }
            )
            idx += 1

    return pd.DataFrame(rows), sku_base_units, sku_archetypes


def generate_retail_dataset(
    output_dir: Path,
    n_skus: int = 50,
    n_days: int = 730,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a reproducible retail/quick-commerce dataset with realistic raw defects.

    Args:
        output_dir: Directory where ``sku_catalog.csv`` and ``raw_sales.csv`` are saved.
        n_skus: Number of SKUs to generate (up to 50 across 5 categories).
        n_days: Number of daily observations per SKU.
        seed: Random seed for full reproducibility.

    Returns:
        Tuple of ``(raw_sales_df, sku_catalog_df)``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sku_catalog, sku_base_units, sku_archetypes = _build_sku_catalog(n_skus, rng)
    dates = pd.date_range(end="2026-11-30", periods=n_days, freq="D")
    day_of_week = dates.dayofweek.to_numpy()
    day_of_year = dates.dayofyear.to_numpy()

    # Weekend uplift (Fri-Sun) and smooth annual seasonality
    weekly_factor = np.where(day_of_week >= 4, 1.22, 0.92)
    yearly_factor = 1.0 + 0.15 * np.sin(2.0 * np.pi * day_of_year / 365.0)

    sales_frames: list[pd.DataFrame] = []
    for idx, sku_row in sku_catalog.iterrows():
        base = sku_base_units[idx]
        archetype = sku_archetypes[idx]

        promo_prob = 0.12
        promo_flag = rng.binomial(1, promo_prob, size=n_days)
        promo_lift = np.where(promo_flag == 1, rng.uniform(1.30, 1.70, size=n_days), 1.0)

        if archetype == "X":
            # Low volatility: CV <= 0.50
            noise = rng.normal(1.0, 0.14, size=n_days).clip(0.55, 1.50)
            expected = base * weekly_factor * yearly_factor * promo_lift * noise
            units = rng.poisson(np.maximum(0.5, expected)).astype(float)
        elif archetype == "Y":
            # Moderate/seasonal volatility: 0.50 < CV <= 1.00
            seasonal_amp = 1.0 + 0.55 * np.sin(2.0 * np.pi * day_of_year / 365.0 + idx)
            noise = rng.lognormal(mean=-0.08, sigma=0.42, size=n_days)
            expected = base * weekly_factor * seasonal_amp * promo_lift * noise
            units = rng.poisson(np.maximum(0.2, expected)).astype(float)
        else:
            # Erratic/intermittent demand: frequent zeros + spikes -> CV > 1.00
            active_prob = 0.35
            active_mask = rng.binomial(1, active_prob, size=n_days)
            burst = rng.lognormal(mean=0.25, sigma=0.85, size=n_days)
            expected = (base / active_prob) * weekly_factor * promo_lift * burst * active_mask
            units = rng.poisson(np.maximum(0.0, expected)).astype(float)

        sales_frames.append(
            pd.DataFrame(
                {
                    "date": dates.strftime("%Y-%m-%d"),
                    "sku_id": sku_row["sku_id"],
                    "units_sold": units,
                    "promo_flag": promo_flag,
                    "unit_price": sku_row["unit_price"],
                }
            )
        )

    raw_sales = pd.concat(sales_frames, ignore_index=True)
    n_rows = len(raw_sales)

    # Inject realistic raw-data defects deterministically
    # 1. Extreme data-entry outlier spikes (~0.05%)
    n_outliers = max(3, int(round(n_rows * 0.0005)))
    outlier_idx = rng.choice(n_rows, size=n_outliers, replace=False)
    raw_sales.loc[outlier_idx, "units_sold"] = np.maximum(
        50.0, raw_sales.loc[outlier_idx, "units_sold"] * 20.0
    )

    # 2. Negative units_sold representing customer returns (~0.3%)
    n_returns = max(5, int(round(n_rows * 0.003)))
    return_idx = rng.choice(n_rows, size=n_returns, replace=False)
    raw_sales.loc[return_idx, "units_sold"] = -rng.integers(1, 6, size=n_returns).astype(float)

    # 3. Missing units_sold (~0.5%)
    n_missing = max(5, int(round(n_rows * 0.005)))
    missing_idx = rng.choice(n_rows, size=n_missing, replace=False)
    raw_sales.loc[missing_idx, "units_sold"] = np.nan

    # 4. Duplicate (date, sku_id) rows (~0.4%)
    n_dups = max(5, int(round(n_rows * 0.004)))
    dup_idx = rng.choice(n_rows, size=n_dups, replace=False)
    raw_sales = pd.concat([raw_sales, raw_sales.iloc[dup_idx]], ignore_index=True)

    # Shuffle slightly so duplicates and defects aren't only at the tail
    raw_sales = raw_sales.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    sku_catalog.to_csv(output_dir / "sku_catalog.csv", index=False)
    raw_sales.to_csv(output_dir / "raw_sales.csv", index=False)
    return raw_sales, sku_catalog
