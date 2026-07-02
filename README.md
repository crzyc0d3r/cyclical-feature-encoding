# cyclical-feature-encoding

A measurable demo of sin/cos encoding for cyclical features — hour of day,
day of week, month, wind direction — showing exactly what the raw linear
representation loses and how much the trigonometric encoding recovers.

## Why

Cyclical features wrap around: hour 23 is one step from hour 0, but encoded
as a plain number they are 23 apart. A good representation needs two
properties the raw value violates:

1. **Wrap-around closeness** — 23 should be near 0.
2. **Equal spacing** — the distance from 0 to 1 should equal the distance
   from 23 to 0.

Mapping the value onto the unit circle with `sin(2*pi*v/period)` and
`cos(2*pi*v/period)` satisfies both (one full circle = one period: 24 hours,
7 weekdays, 12 months, 360 degrees).

The demo trains the same models on a synthetic hourly-demand task (a smooth
periodic signal with an evening peak) using the raw hour vs the sin/cos pair,
and reports overall RMSE plus RMSE restricted to the midnight wrap-around
hours (22, 23, 0, 1) — where the raw encoding hurts most. A linear model goes
from useless to near-perfect; a random forest mainly improves at the
boundary. Both encoding properties are also verified numerically.

## CODE MAP

| File | Responsibility |
| --- | --- |
| `encoding.py` | `encode_cyclic` (sin/cos transform), circle distance helper, numeric check of the two representation properties |
| `main.py` | Synthetic hourly-demand data, raw-vs-cyclic training for LinearRegression and RandomForest, RMSE table (overall + midnight region), `cyclic_encoding_fit.png` |

## Architecture

```mermaid
flowchart LR
    D[synthetic hourly demand<br/>smooth across midnight] --> R[raw hour feature]
    D --> C[encoding.py<br/>sin/cos pair]
    R --> M[LinearRegression + RandomForest]
    C --> M
    M --> T[RMSE table<br/>overall + wrap-around hours]
    M --> P[cyclic_encoding_fit.png]
```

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
