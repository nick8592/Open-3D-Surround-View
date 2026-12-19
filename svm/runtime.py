"""Production-style surround-view runtime: health monitoring, degradation, timing.

``SurroundViewRuntime`` consumes one ``svm.health.Frame`` per camera per tick
and produces the composited view plus everything an HMI and a diagnostic
manager need:

* per-camera health (``svm.health``) with debounced faults;
* a system state machine:

  - ``NORMAL``      every camera healthy;
  - ``DEGRADED``    up to ``max_faulted_cameras`` cameras in FAULT and no
                    critical camera lost: the faulted cameras are dropped, the
                    remaining weights renormalise exactly (fixed-point rule in
                    ``svm.lut_fixed``), and the area no healthy camera covers is
                    returned as ``fault_blind_mask`` for the HMI to hatch;
  - ``UNAVAILABLE`` too many cameras or a critical camera lost: the runtime
                    stops showing camera content (safe state) and the HMI shows
                    a "surround view unavailable" screen;

* optional per-frame gain tracking (``OnlineGainCompensator``), frozen while
  the system is not NORMAL so a failing camera cannot pull the others' gains;
* per-stage latency with a frame budget and a deadline-miss counter.

The pixel path uses the fixed-point LUT. Sampling goes through ``cv2.remap``
with OpenCV's own fixed-point maps (same 1/32 px grid and rounding as the
spec). On the demo package it matches the reference bit for bit, but OpenCV
does not promise that interpolation detail across versions or SIMD back ends,
so the tests compare against ``compose_fixed_reference``. The C++ runtime
implements the reference directly. The blending and gain arithmetic here is
the reference.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from svm.health import CameraHealthMonitor, CameraStatus, Frame, HealthConfig, Level
from svm.lut_fixed import FRAC_BITS, FRAC_ONE, GAIN_ONE, GAIN_Q, INVALID, quantize_gain


_UNUSABLE_NOW = frozenset({"MISSING", "SIZE"})


class SystemState(IntEnum):
    NORMAL = 0
    DEGRADED = 1
    UNAVAILABLE = 2


@dataclass
class RuntimeConfig:
    health: HealthConfig = field(default_factory=HealthConfig)
    max_faulted_cameras: int = 1
    critical_cameras: Tuple[str, ...] = ()
    frame_budget_ms: float = 33.3
    fill_bgr: Tuple[int, int, int] = (0, 0, 0)
    online_gain: bool = False
    online_gain_per_channel: bool = True
    latency_window: int = 600


@dataclass
class RuntimeResult:
    frame_index: int
    image: np.ndarray
    state: SystemState
    camera_status: Dict[str, CameraStatus]
    enabled_cameras: Tuple[str, ...]
    fault_blind_mask: np.ndarray
    gains_q88: Dict[str, np.ndarray]
    timings_ms: Dict[str, float]
    deadline_missed: bool


def dequantize_package(package: Mapping[str, object]) -> Dict[str, Dict[str, np.ndarray]]:
    """Float LUT dicts (``svm.io.load_lut`` layout) reconstructed from a fixed-point package."""
    out = {}
    for c in package["cameras"]:
        valid = c["xi"] != INVALID
        mx = np.where(valid, c["xi"].astype(np.float32) + c["fx"].astype(np.float32) / FRAC_ONE, -1.0)
        my = np.where(valid, c["yi"].astype(np.float32) + c["fy"].astype(np.float32) / FRAC_ONE, -1.0)
        out[c["name"]] = {
            "map_x": mx.astype(np.float32),
            "map_y": my.astype(np.float32),
            "weight": (c["w"].astype(np.float32) / 255.0),
            "valid_mask": valid & (c["w"] > 0),
            "image_size": np.array(c["image_size"], dtype=np.int32),
        }
    return out


def gain_table(gain_q88: np.ndarray) -> np.ndarray:
    """256x1x3 lookup table implementing ``min(255, (v * g + 128) >> 8)`` per BGR channel."""
    v = np.arange(256, dtype=np.int64)[:, None]
    g = np.asarray(gain_q88, dtype=np.int64).reshape(1, 3)
    return np.minimum(255, (v * g + GAIN_ONE // 2) >> GAIN_Q).astype(np.uint8).reshape(256, 1, 3)


def rounded_divide(acc: np.ndarray, s: np.ndarray, uncovered: np.ndarray, fill_bgr) -> np.ndarray:
    """``(acc + s//2) // s`` per channel for acc <= 255*s, computed exactly via float32."""
    half = (s >> 1).astype(np.float32) + np.float32(0.5)
    inv = np.float32(1.0) / np.maximum(s, 1).astype(np.float32)
    q = cv2.multiply(cv2.add(acc, cv2.merge([half] * 3), dtype=cv2.CV_32F), cv2.merge([inv] * 3))
    out = q.astype(np.uint8)  # truncation == floor for these non-negative values
    out[uncovered] = fill_bgr
    return out


class SurroundViewRuntime:
    def __init__(
        self,
        package: Mapping[str, object],
        config: Optional[RuntimeConfig] = None,
        manifest: Optional[Mapping[str, object]] = None,
    ) -> None:
        self.cfg = config or RuntimeConfig()
        self.manifest = dict(manifest) if manifest else {}
        self.height = int(package["height"])
        self.width = int(package["width"])
        self.cameras: List[str] = [c["name"] for c in package["cameras"]]
        self._cams = {c["name"]: c for c in package["cameras"]}

        # OpenCV fixed-point remap maps: CV_16SC2 integer part + CV_16UC1 table index
        # Each camera is only sampled inside the bounding box of its non-zero
        # weights (a side camera covers well under half of the output).
        self._map1: Dict[str, np.ndarray] = {}
        self._map2: Dict[str, np.ndarray] = {}
        self._roi: Dict[str, Tuple[slice, slice]] = {}
        self._w1: Dict[str, np.ndarray] = {}
        self._w3: Dict[str, np.ndarray] = {}
        for name, c in self._cams.items():
            ys, xs = np.nonzero(c["w"])
            if len(ys) == 0:
                roi = (slice(0, 0), slice(0, 0))
            else:
                roi = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
            self._roi[name] = roi
            valid = c["xi"][roi] != INVALID
            # Push invalid pixels far outside every image so BORDER_CONSTANT returns 0
            xi = np.where(valid, c["xi"][roi], -16384).astype(np.int16)
            yi = np.where(valid, c["yi"][roi], -16384).astype(np.int16)
            self._map1[name] = np.ascontiguousarray(np.dstack((xi, yi)))
            self._map2[name] = (c["fy"][roi].astype(np.uint16) << FRAC_BITS) | c["fx"][roi].astype(np.uint16)
            self._w1[name] = c["w"][roi].astype(np.int32)
            self._w3[name] = cv2.merge([c["w"][roi].astype(np.uint16)] * 3)
        self._static_gain = {n: np.asarray(c["gain_q88"], dtype=np.uint16) for n, c in self._cams.items()}
        self._nominal_cover = sum(c["w"].astype(np.uint32) for c in self._cams.values()) > 0

        sizes = {n: tuple(c["image_size"]) for n, c in self._cams.items()}
        self.monitor = CameraHealthMonitor(self.cameras, sizes, self.cfg.health)
        self._compensator = None
        if self.cfg.online_gain:
            from svm.photometric import OnlineGainCompensator

            self._compensator = OnlineGainCompensator(
                dequantize_package(package), cameras=self.cameras, per_channel=self.cfg.online_gain_per_channel
            )
        self._gains = dict(self._static_gain)
        self._frame_index = 0
        self._timings: Dict[str, Deque[float]] = {}
        self._deadline_misses = 0

    @classmethod
    def from_package_dir(
        cls,
        pkg_dir: str,
        config: Optional[RuntimeConfig] = None,
        **expectations,
    ) -> "SurroundViewRuntime":
        """Load a verified runtime package (see ``svm.artifacts.load_runtime_package``)."""
        from svm.artifacts import load_runtime_package

        manifest, package = load_runtime_package(pkg_dir, **expectations)
        return cls(package, config=config, manifest=manifest)

    # ------------------------------------------------------------------
    def _system_state(self, status: Mapping[str, CameraStatus]) -> SystemState:
        faulted = [c for c, s in status.items() if s.level == Level.FAULT]
        if not faulted:
            return SystemState.NORMAL
        if len(faulted) > self.cfg.max_faulted_cameras or any(c in self.cfg.critical_cameras for c in faulted):
            return SystemState.UNAVAILABLE
        return SystemState.DEGRADED

    def _record(self, timings: Mapping[str, float]) -> None:
        for k, v in timings.items():
            dq = self._timings.setdefault(k, deque(maxlen=self.cfg.latency_window))
            dq.append(v)

    def latency_stats(self) -> Dict[str, object]:
        stats: Dict[str, object] = {}
        for k, dq in self._timings.items():
            a = np.asarray(dq, dtype=np.float64)
            stats[k] = {
                "p50": float(np.percentile(a, 50)),
                "p95": float(np.percentile(a, 95)),
                "p99": float(np.percentile(a, 99)),
                "max": float(a.max()),
            }
        stats["frames"] = self._frame_index
        stats["deadline_misses"] = self._deadline_misses
        stats["frame_budget_ms"] = self.cfg.frame_budget_ms
        return stats

    def compose(
        self, images: Mapping[str, np.ndarray], enabled: Sequence[str], gains_q88: Mapping[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fixed-point composition over ``enabled`` cameras. Returns (bgr, uncovered mask).

        Integer-exact to ``compose_fixed_reference`` given the same samples:
        the gain uses a 256-entry table per channel, the weighted sum is
        integer, and the final rounding division ``(acc + S//2) // S`` is done
        as ``trunc((acc + S//2 + 0.5) * (1/S))`` in float32. That shortcut is
        exact because the true quotient sits at least 0.5/S away from an
        integer, far above float32 rounding error for acc <= 255*255 (checked
        exhaustively over all S and acc in the tests).
        """
        h, w = self.height, self.width
        acc = np.zeros((h, w, 3), dtype=np.int32)
        s = np.zeros((h, w), dtype=np.int32)
        for name in enabled:
            if self._w3[name].size == 0:
                continue
            roi = self._roi[name]
            p = cv2.remap(
                images[name], self._map1[name], self._map2[name], cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
            )
            g = np.asarray(gains_q88[name])
            if np.any(g != GAIN_ONE):
                p = cv2.LUT(p, gain_table(g))
            acc[roi] = cv2.add(acc[roi], cv2.multiply(p, self._w3[name], dtype=cv2.CV_16U), dtype=cv2.CV_32S)
            s[roi] += self._w1[name]
        uncovered = s == 0
        return rounded_divide(acc, s, uncovered, self.cfg.fill_bgr), uncovered

    def process(self, frames: Mapping[str, Optional[Frame]]) -> RuntimeResult:
        t0 = time.perf_counter()
        status = self.monitor.update(frames)
        state = self._system_state(status)
        t1 = time.perf_counter()

        # A camera still debouncing (WARNING) is used unless this very frame is
        # unusable: no image, a stale image, or the wrong resolution is never
        # composited, even before the fault is confirmed.
        enabled = tuple(
            c
            for c in self.cameras
            if status[c].level != Level.FAULT and not _UNUSABLE_NOW.intersection(status[c].raw_reasons)
        )
        images = {c: frames[c].image for c in enabled}

        if self._compensator is not None and state == SystemState.NORMAL and len(enabled) == len(self.cameras):
            live = self._compensator.update(images)
            self._gains = {c: quantize_gain(live[c]) for c in self.cameras}
        t2 = time.perf_counter()

        if state == SystemState.UNAVAILABLE:
            image = np.full((self.height, self.width, 3), self.cfg.fill_bgr, dtype=np.uint8)
            fault_blind = self._nominal_cover.copy()
            enabled = ()
        else:
            image, uncovered = self.compose(images, enabled, self._gains)
            fault_blind = uncovered & self._nominal_cover
        t3 = time.perf_counter()

        timings = {
            "health_ms": (t1 - t0) * 1e3,
            "gain_ms": (t2 - t1) * 1e3,
            "compose_ms": (t3 - t2) * 1e3,
            "total_ms": (t3 - t0) * 1e3,
        }
        missed = timings["total_ms"] > self.cfg.frame_budget_ms
        self._deadline_misses += int(missed)
        self._record(timings)
        result = RuntimeResult(
            frame_index=self._frame_index,
            image=image,
            state=state,
            camera_status=status,
            enabled_cameras=enabled,
            fault_blind_mask=fault_blind,
            gains_q88=dict(self._gains),
            timings_ms=timings,
            deadline_missed=missed,
        )
        self._frame_index += 1
        return result


def render_hmi(result: RuntimeResult, scale_text: float = 0.7) -> np.ndarray:
    """Driver-facing presentation: hatch fault-blind areas and show a status banner."""
    img = result.image.copy()
    h, w = img.shape[:2]
    if result.state == SystemState.UNAVAILABLE:
        img[:] = (30, 30, 30)
        msg = "SURROUND VIEW UNAVAILABLE"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale_text * 1.2, 2)
        cv2.putText(img, msg, ((w - tw) // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX, scale_text * 1.2, (0, 200, 255), 2)
        sub = "Check surroundings directly"
        (tw2, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, scale_text, 1)
        cv2.putText(img, sub, ((w - tw2) // 2, h // 2 + th + 20), cv2.FONT_HERSHEY_SIMPLEX, scale_text, (220, 220, 220), 1)
        return img

    blind = result.fault_blind_mask
    if np.any(blind):
        yy, xx = np.mgrid[0:h, 0:w]
        stripes = ((xx + yy) // 12) % 2 == 0
        img[blind & stripes] = (0, 140, 255)
        img[blind & ~stripes] = (40, 40, 40)
    faulted = [f"{c.replace('Cam_', '').upper()}: {'/'.join(s.reasons)}"
               for c, s in result.camera_status.items() if s.level == Level.FAULT]
    if faulted:
        banner = "CAMERA FAULT - " + ", ".join(faulted)
        cv2.rectangle(img, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(img, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, scale_text * 0.8, (0, 200, 255), 2)
    return img
