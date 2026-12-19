"""Per-camera health monitoring with debounced fault detection.

A production surround-view system must detect when a camera stops delivering
usable images and switch to a safe, clearly marked degraded view instead of
showing stale or misleading pixels.

The exposure checks use a 1/8 area-downsampled greyscale copy. The
frozen-frame check compares a 2x point-sampled greyscale copy instead, because
area averaging would smooth away the sensor noise it relies on.

Checks and the fault they raise (DTC-style reason codes):

* ``MISSING``    no frame, or its timestamp is older than ``max_age_ms``
                 relative to the newest camera frame (link loss, dropped frames).
* ``SIZE``       resolution differs from the calibrated image size.
* ``BLACK``      mean and 99th percentile both near zero (lens covered, no
                 video signal). A dark scene still has texture and a brighter
                 tail, which keeps it below this threshold.
* ``SATURATED``  most pixels clipped at full scale (direct glare, ISP failure).
* ``FROZEN``     the sequence counter does not advance or, when no counter is
                 provided, the frame is pixel-identical to the previous one for
                 ``frozen_frames`` frames. Real sensors always have temporal
                 noise, so exact repetition means a stuck buffer. A static scene
                 from a noise-free or heavily denoised source would also trip the
                 pixel fallback; supply ``seq`` whenever the transport has one.
* ``DESYNC``     (warning only) timestamp differs from the median of all
                 cameras by more than ``sync_tolerance_ms``.

Debouncing follows the usual automotive diagnostic pattern: a camera enters
FAULT only after ``fault_debounce`` consecutive failing frames and returns to OK
only after ``recover_debounce`` consecutive passing frames (hysteresis), so a
single bad frame neither blanks the view nor makes it flicker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


class Level(IntEnum):
    OK = 0
    WARNING = 1
    FAULT = 2


FAULT_REASONS = ("MISSING", "SIZE", "BLACK", "SATURATED", "FROZEN")
WARNING_REASONS = ("DESYNC",)


@dataclass
class HealthConfig:
    downsample: int = 8
    max_age_ms: float = 100.0
    sync_tolerance_ms: float = 25.0
    black_mean: float = 8.0
    black_p99: float = 24.0
    saturated_level: int = 250
    saturated_fraction: float = 0.85
    frozen_mad: float = 0.02
    frozen_frames: int = 2
    fault_debounce: int = 3
    recover_debounce: int = 15


@dataclass
class Frame:
    image: Optional[np.ndarray]
    timestamp_ms: float
    seq: Optional[int] = None


@dataclass
class CameraStatus:
    level: Level = Level.OK
    reasons: Tuple[str, ...] = ()
    raw_reasons: Tuple[str, ...] = ()
    bad_streak: int = 0
    good_streak: int = 0


@dataclass
class _CameraState:
    status: CameraStatus = field(default_factory=CameraStatus)
    prev_small: Optional[np.ndarray] = None
    prev_seq: Optional[int] = None
    repeat_count: int = 0
    latched: Tuple[str, ...] = ()


class CameraHealthMonitor:
    """Tracks per-camera status across frames."""

    def __init__(
        self,
        cameras: Sequence[str],
        image_sizes: Mapping[str, Tuple[int, int]],
        config: Optional[HealthConfig] = None,
    ) -> None:
        self.cameras = list(cameras)
        self.image_sizes = {c: (int(s[0]), int(s[1])) for c, s in image_sizes.items()}
        self.cfg = config or HealthConfig()
        self._state: Dict[str, _CameraState] = {c: _CameraState() for c in self.cameras}

    def reset(self) -> None:
        self._state = {c: _CameraState() for c in self.cameras}

    def _instant_checks(self, cam: str, frame: Optional[Frame], newest_ms: float, median_ms: float) -> List[str]:
        cfg = self.cfg
        st = self._state[cam]
        if frame is None or frame.image is None:
            st.prev_small = None
            return ["MISSING"]
        reasons: List[str] = []
        if newest_ms - frame.timestamp_ms > cfg.max_age_ms:
            reasons.append("MISSING")
        img = frame.image
        exp_w, exp_h = self.image_sizes.get(cam, (img.shape[1], img.shape[0]))
        if img.shape[1] != exp_w or img.shape[0] != exp_h:
            st.prev_small = None
            return reasons + ["SIZE"]

        # Point-sample every other pixel (no averaging, so per-pixel sensor noise
        # survives for the frozen check), then area-average for exposure stats.
        sub = img[::2, ::2]
        gray = sub if sub.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(sub), cv2.COLOR_BGR2GRAY)
        ds = max(1, int(cfg.downsample) // 2)
        small = cv2.resize(
            gray, (max(1, gray.shape[1] // ds), max(1, gray.shape[0] // ds)), interpolation=cv2.INTER_AREA
        )
        # Ignore the black corners outside the fisheye image circle
        h, w = small.shape
        yy, xx = np.mgrid[0:h, 0:w]
        inside = ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2 <= 0.8
        vals = small[inside].astype(np.float32)

        if vals.mean() < cfg.black_mean and np.percentile(vals, 99) < cfg.black_p99:
            reasons.append("BLACK")
        if np.mean(vals >= cfg.saturated_level) > cfg.saturated_fraction:
            reasons.append("SATURATED")

        if frame.seq is not None:
            repeated = st.prev_seq is not None and frame.seq == st.prev_seq
            st.prev_seq = frame.seq
        else:
            prev = st.prev_small
            repeated = prev is not None and prev.shape == gray.shape and float(
                np.mean(cv2.absdiff(prev, gray))
            ) < cfg.frozen_mad
            st.prev_small = gray
        st.repeat_count = st.repeat_count + 1 if repeated else 0
        # A uniform black/white image has no noise left to judge; report the root cause only
        if st.repeat_count >= cfg.frozen_frames and not {"BLACK", "SATURATED"} & set(reasons):
            reasons.append("FROZEN")

        if abs(frame.timestamp_ms - median_ms) > cfg.sync_tolerance_ms and "MISSING" not in reasons:
            reasons.append("DESYNC")
        return reasons

    def update(self, frames: Mapping[str, Optional[Frame]]) -> Dict[str, CameraStatus]:
        stamps = [f.timestamp_ms for f in frames.values() if f is not None and f.image is not None]
        newest = max(stamps) if stamps else 0.0
        median = float(np.median(stamps)) if stamps else 0.0
        cfg = self.cfg
        out: Dict[str, CameraStatus] = {}
        for cam in self.cameras:
            st = self._state[cam]
            raw = self._instant_checks(cam, frames.get(cam), newest, median)
            faults = tuple(r for r in raw if r in FAULT_REASONS)
            warns = tuple(r for r in raw if r in WARNING_REASONS)
            s = st.status
            if faults:
                s.bad_streak += 1
                s.good_streak = 0
            else:
                s.good_streak += 1
                s.bad_streak = 0

            if s.level == Level.FAULT:
                if s.good_streak >= cfg.recover_debounce:
                    s.level = Level.OK
                    st.latched = ()
                elif faults:
                    st.latched = tuple(sorted(set(st.latched) | set(faults)))
            elif s.bad_streak >= cfg.fault_debounce:
                s.level = Level.FAULT
                st.latched = faults

            if s.level == Level.FAULT:
                s.reasons = st.latched
            elif faults or warns:
                # Pending fault (still debouncing) or warning-only condition
                s.level = Level.WARNING
                s.reasons = faults + warns
            else:
                s.level = Level.OK
                s.reasons = ()
            s.raw_reasons = tuple(raw)
            out[cam] = CameraStatus(s.level, s.reasons, s.raw_reasons, s.bad_streak, s.good_streak)
        return out
