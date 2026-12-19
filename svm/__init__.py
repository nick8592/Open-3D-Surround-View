"""Core library for Open-3D-Surround-View.

Provides shared, pure-function implementations of vehicle geometry,
fisheye calibration, LUT projection/stitching, photometric gain compensation,
and asset I/O so pipeline scripts stay thin and mathematically consistent.
"""

__all__ = [
    "adas",
    "calibration",
    "geometry",
    "io",
    "metrics",
    "photometric",
    "projection",
    "synthetic",
]
