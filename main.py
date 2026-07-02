"""Measure the payoff of cyclical encoding on a synthetic hourly-demand task.

The target is a smooth periodic function of the hour of day (plus noise), the
kind of pattern behind traffic, energy load, or order volume. We train the
same models on (a) the raw hour 0-23 and (b) the sin/cos encoding, then
compare RMSE overall and specifically around the midnight wrap-around.

Usage:
    python main.py            # metrics + cyclic_encoding_fit.png
    python main.py --no-plot  # metrics only
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from encoding import demo_distance_property, encode_cyclic

PERIOD = 24.0


def make_data(n: int = 3000, seed: int = 7):
    """Simulate hourly demand: an evening peak, smooth across midnight."""
    rng = np.random.default_rng(seed)
    hours = rng.integers(0, 24, size=n).astype(float)
    # Peak around 21:00; the function is smooth across the 23 -> 0 boundary.
    y = (10.0
         + 6.0 * np.sin(2.0 * np.pi * (hours - 15.0) / PERIOD)
         + rng.normal(0.0, 0.8, size=n))
    return hours, y


def evaluate(model_factory, X_train, X_test, y_train, y_test,
             hours_test, boundary_mask):
    model = model_factory()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    rmse_boundary = float(np.sqrt(mean_squared_error(
        y_test[boundary_mask], pred[boundary_mask])))
    return rmse, rmse_boundary, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    print("Distance properties of the encoding:")
    print(demo_distance_property())
    print()

    hours, y = make_data()
    X_raw = hours.reshape(-1, 1)
    X_cyc = encode_cyclic(hours, PERIOD)

    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.3, random_state=0)
    hours_test = hours[idx_test]
    # Boundary region: the hours around midnight, where the raw encoding
    # tears the smooth curve apart (22, 23, 0, 1).
    boundary = np.isin(hours_test, [22.0, 23.0, 0.0, 1.0])

    factories = [
        ("LinearRegression", lambda: LinearRegression()),
        ("RandomForest", lambda: RandomForestRegressor(
            n_estimators=200, random_state=0)),
    ]

    header = (f"{'model':<18} {'features':<10} {'RMSE':>7} {'RMSE @ midnight':>16}")
    print(header)
    print("-" * len(header))
    fitted = {}
    for name, factory in factories:
        for feat_name, X in (("raw hour", X_raw), ("sin/cos", X_cyc)):
            rmse, rmse_b, model = evaluate(
                factory, X[idx_train], X[idx_test],
                y[idx_train], y[idx_test], hours_test, boundary)
            fitted[(name, feat_name)] = model
            print(f"{name:<18} {feat_name:<10} {rmse:>7.3f} {rmse_b:>16.3f}")

    print()
    print("Reading the results:")
    print("- Linear regression on the raw hour cannot represent a periodic")
    print("  signal at all; on sin/cos it recovers it almost perfectly.")
    print("- The random forest fits the interior fine either way, but the raw")
    print("  encoding hurts around midnight, where hour 23 and hour 0 look")
    print("  maximally far apart to the model.")

    if not args.no_plot:
        grid_hours = np.linspace(0, 23.99, 400)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(hours, y, s=4, alpha=0.15, color="gray", label="data")
        curves = [
            ("LinearRegression", "raw hour", grid_hours.reshape(-1, 1), "tab:red"),
            ("LinearRegression", "sin/cos", encode_cyclic(grid_hours, PERIOD), "tab:green"),
        ]
        for name, feat, Xg, color in curves:
            ax.plot(grid_hours, fitted[(name, feat)].predict(Xg),
                    color=color, linewidth=2, label=f"{name} on {feat}")
        ax.set_xlabel("hour of day")
        ax.set_ylabel("demand")
        ax.set_title("Raw hour vs sin/cos encoding (linear model)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("cyclic_encoding_fit.png", dpi=150)
        print("\nsaved cyclic_encoding_fit.png")


if __name__ == "__main__":
    main()
