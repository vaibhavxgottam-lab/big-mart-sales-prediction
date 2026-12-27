"""Predict outlet sales for products from store and item attributes.

Run:  python main.py
"""

import argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

FEATURES = ["item_weight", "item_fat_content", "item_visibility", "item_mrp",
            "outlet_age_years", "outlet_size", "outlet_location_tier", "outlet_type"]
TYPE_FACTOR = np.array([1.10, 0.95, 1.00, 0.90])  # grocery, supermarket 1/2/3


def make_dataset(n=2600, seed=53):
    rng = np.random.default_rng(seed)
    weight = rng.uniform(4, 22, n)
    fat = rng.integers(0, 2, n)                       # 0 low fat, 1 regular
    visibility = np.clip(rng.lognormal(-3.2, 0.5, n), 0.01, 0.25)
    mrp = rng.uniform(30, 270, n)
    outlet_age = rng.integers(1, 25, n)
    size = rng.integers(0, 3, n)                      # small, medium, high
    tier = rng.integers(0, 3, n)                      # tier 1, 2, 3
    otype = rng.integers(0, 4, n)

    sales = (
        520 + 12.0 * mrp
        + 2.0 * weight * (0.5 + fat * 0.3)
        + 450 * visibility
        + 25 * outlet_age
        + 180 * size
        + 220 * (tier == 0) + 90 * (tier == 1)
    ) * TYPE_FACTOR[otype] + rng.normal(0, 160, n)
    x = np.column_stack([weight, fat, visibility, mrp, outlet_age, size, tier, otype])
    return x, np.clip(sales, 30, None)


def train_and_report(seed=42):
    x, y = make_dataset()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=seed)
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    model.fit(x_tr, y_tr)
    pred = model.predict(x_te)
    print(f"RMSE: {root_mean_squared_error(y_te, pred):.1f}   MAE: {mean_absolute_error(y_te, pred):.1f}   R2: {r2_score(y_te, pred):.3f}")
    return model


def predict(model, **kw):
    row = np.array([[kw[name] for name in FEATURES]])
    return float(model.predict(row)[0])


def main():
    parser = argparse.ArgumentParser(description="Big Mart outlet sales prediction")
    args = parser.parse_args()
    model = train_and_report()

    small = predict(model, item_weight=9, item_fat_content=0, item_visibility=0.05, item_mrp=75,
                    outlet_age_years=5, outlet_size=0, outlet_location_tier=2, outlet_type=0)
    large = predict(model, item_weight=17, item_fat_content=1, item_visibility=0.12, item_mrp=220,
                    outlet_age_years=18, outlet_size=2, outlet_location_tier=0, outlet_type=1)
    print(f"Small grocery store, low-MRP item:      expected sales {small:.0f}")
    print(f"Large tier-1 supermarket, premium item: expected sales {large:.0f}")


if __name__ == "__main__":
    main()
