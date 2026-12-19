"""Core library for Open-3D-Surround-View.

Provides shared, pure-function implementations of vehicle geometry,
fisheye calibration, LUT projection/stitching, photometric gain compensation,
and asset I/O so pipeline scripts stay thin and mathematically consistent.
"""

__version__ = "0.5.0"  # keep in sync with pyproject.toml (checked by tests)

__all__ = [
    "adas",
    "artifacts",
    "calibration",
    "geometry",
    "health",
    "io",
    "lut_fixed",
    "metrics",
    "photometric",
    "projection",
    "runtime",
    "synthetic",
]
