# Encoding cyclical features with sine and cosine

Compare a raw hour feature with its sine and cosine representation.
The experiment reports prediction errors over the full day and near
midnight, where a linear encoding puts adjacent hours far apart.

## Why

Cyclical features wrap around: hour 23 is one step from hour 0, but encoded
as a plain number they are 23 apart. A good representation needs two
properties the raw value violates:

1. **Wrap-around closeness** — 23 should be near 0.
2. **Equal spacing** — the distance from 0 to 1 should equal the distance
   from 23 to 0.

For value $`v`$ on a cycle of period $`P`$, encode the angle as a pair
of features on the unit circle.

```math
x_1=\sin\left(\frac{2\pi v}{P}\right),\qquad
x_2=\cos\left(\frac{2\pi v}{P}\right)
```

Choose a period of 24 for hours, 7 for weekdays, 12 for months or 360
for directions in degrees. Adjacent values now have the same distance
even where the cycle wraps.

The demo trains the same models on a synthetic hourly-demand task (a smooth
periodic signal with an evening peak) using the raw hour vs the sin/cos pair,
and reports overall RMSE plus RMSE restricted to the midnight wrap-around
hours (22, 23, 0, 1) — where the raw encoding hurts most. A linear model goes
from useless to near-perfect; a random forest mainly improves at the
boundary. Both encoding properties are also verified numerically.

## Code map

| File | Responsibility |
| --- | --- |
| `encoding.py` | `encode_cyclic` (sin/cos transform), circle distance helper, numeric check of the two representation properties |
| `main.py` | Synthetic hourly-demand data, raw-vs-cyclic training for LinearRegression and RandomForest, RMSE table (overall + midnight region), `cyclic_encoding_fit.png` |

## Architecture

![Encoding cyclical features with sine and cosine · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python main.py            # metrics + figure
python main.py --no-plot  # metrics only
```

Runs in a few seconds on CPU.

## Extending

The same transform applies to any periodic feature: weekdays (`period=7`),
months (`period=12`), wind direction in degrees (`period=360`), moon phases,
or seasons, once mapped to a cyclic ordinal.

## References

- scikit-learn time-related feature engineering example (includes cyclic
  spline and sin/cos encodings):
  https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
