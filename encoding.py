"""Sin/cos encoding for cyclical features (hour, weekday, month, ...).

A cyclical feature repeats: hour 23 is one step from hour 0, but the raw
linear representation puts them 23 apart. Mapping the value onto a circle
fixes both properties a good representation needs:

1. wrap-around closeness: encode(23) is close to encode(0)
2. equal spacing: dist(encode(0), encode(1)) == dist(encode(23), encode(0))

The full circle (2*pi) represents one period: 24 for hours, 7 for weekdays,
12 for months, 360 for wind direction in degrees, and so on.
"""

import numpy as np


def encode_cyclic(values, period: float) -> np.ndarray:
    """Map values with the given period onto the unit circle.

    Returns an (n, 2) array of [sin, cos] columns.
    """
    angle = 2.0 * np.pi * np.asarray(values, dtype=float) / period
    return np.column_stack([np.sin(angle), np.cos(angle)])


def circle_distance(a, b, period: float) -> float:
    """Compute euclidean distance between two encoded scalar values."""
    ea = encode_cyclic([a], period)[0]
    eb = encode_cyclic([b], period)[0]
    return float(np.linalg.norm(ea - eb))


def demo_distance_property(period: float = 24.0) -> str:
    """Show that the wrap-around and equal-spacing properties hold."""
    d_01 = circle_distance(0, 1, period)
    d_23_0 = circle_distance(23, 0, period)
    d_raw_01 = 1.0
    d_raw_23_0 = 23.0
    return (f"raw:    |0 - 1| = {d_raw_01:.2f},  |23 - 0| = {d_raw_23_0:.2f}  (23x apart)\n"
            f"cyclic: |enc(0)-enc(1)| = {d_01:.4f},  |enc(23)-enc(0)| = {d_23_0:.4f}  (equal)")
