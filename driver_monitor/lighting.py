"""Hysteresis day/night model switching driven by face crop brightness."""
from dataclasses import dataclass
from math import isfinite

from .models import Classifier, read_manifest, validate_config_manifest_roi


LIGHTING_MODE_CODES = {"auto": 0, "day": 1, "night": 2}
LIGHTING_MODE_NAMES = {0: "auto", 1: "day", 2: "night"}


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)


@dataclass(frozen=True)
class LightingRoute:
    branch: str
    changed: bool
    brightness: float | None
    confirming_seconds: float = 0.0
    mode: str = "auto"


class LightingGate:
    """Switch between day and night branches only after sustained brightness change."""

    def __init__(self, enter_brightness=65.0, exit_brightness=80.0,
                 confirm_seconds=1.5, max_frame_gap_seconds=0.25):
        if any(not _finite_number(v) for v in (enter_brightness, exit_brightness, confirm_seconds, max_frame_gap_seconds)):
            raise ValueError("lighting gate thresholds must be finite numbers")
        if not 0 < enter_brightness < exit_brightness <= 255.0:
            raise ValueError("invalid lighting hysteresis thresholds")
        if confirm_seconds <= 0 or max_frame_gap_seconds <= 0:
            raise ValueError("lighting time limits must be positive")
        self.enter = float(enter_brightness)
        self.exit = float(exit_brightness)
        self.confirm = float(confirm_seconds)
        self.max_gap = float(max_frame_gap_seconds)
        self.reset()

    def reset(self):
        self.last = None
        self.since = None
        self.branch = "day"

    def update(self, t, brightness=None, *, valid=True):
        if not _finite_number(t):
            self.last = None
            self.since = None
            return LightingRoute(self.branch, False, None, 0.0)
        if self.last is not None and (t <= self.last or t - self.last > self.max_gap + 1e-9):
            # Keep active branch across brief frame gaps; clear only the pending timer.
            self.since = None
        self.last = float(t)
        if not valid or brightness is None or not _finite_number(brightness):
            self.since = None
            return LightingRoute(self.branch, False, None, 0.0)
        value = float(brightness)
        before = self.branch
        if self.branch == "day":
            if value <= self.enter:
                if self.since is None:
                    self.since = self.last
                if self.last - self.since >= self.confirm - 1e-9:
                    self.branch = "night"
                    self.since = None
            else:
                self.since = None
        else:
            if value >= self.exit:
                if self.since is None:
                    self.since = self.last
                if self.last - self.since >= self.confirm - 1e-9:
                    self.branch = "day"
                    self.since = None
            else:
                self.since = None
        confirming = 0.0 if self.since is None else self.last - self.since
        return LightingRoute(self.branch, before != self.branch, value, confirming)


class LightingRouter:
    """Select either the day or night pair of eye and yawn classifiers."""

    def __init__(self, day_eye, day_yawn, config, mode_control=None):
        self.day_eye = day_eye
        self.day_yawn = day_yawn
        self.night_eye = None
        self.night_yawn = None
        self.mode_control = mode_control
        self._branch = "day"
        try:
            night_manifest = read_manifest(config.night_manifest)
            validate_config_manifest_roi(config, night_manifest)
            self.night_eye = Classifier(config.night_manifest, "eye", config.backend, config.cpu_threads)
            self.night_yawn = Classifier(config.night_manifest, "yawn", config.backend, config.cpu_threads)
            self.gate = LightingGate(
                config.night_enter_brightness,
                config.night_exit_brightness,
                config.night_confirm_seconds,
                config.monitor.max_frame_gap_seconds,
            )
        except Exception:
            self.close()
            raise

    def warmup(self, sample):
        self.night_eye.predict(sample)
        self.night_yawn.predict(sample)

    def current_mode(self):
        if self.mode_control is None:
            return "auto"
        return LIGHTING_MODE_NAMES.get(int(self.mode_control.value), "auto")

    def select(self, result, t):
        mode = self.current_mode()
        valid = result.quality == "usable" and result.crops is not None
        brightness = result.metrics.get("brightness_median") if valid else None
        if mode == "auto":
            gate_route = self.gate.update(t, brightness, valid=valid)
            target_branch = gate_route.branch
            confirming = gate_route.confirming_seconds
            route_brightness = gate_route.brightness
        else:
            self.gate.branch = mode
            self.gate.since = None
            target_branch = mode
            confirming = 0.0
            route_brightness = float(brightness) if (valid and _finite_number(brightness)) else None
        changed = target_branch != self._branch
        self._branch = target_branch
        route = LightingRoute(target_branch, changed, route_brightness, confirming, mode=mode)
        result.metrics.update(
            lighting_branch=route.branch,
            lighting_mode=route.mode,
            lighting_brightness=route.brightness,
            lighting_confirming_seconds=route.confirming_seconds,
        )
        if route.branch == "night":
            return self.night_eye, self.night_yawn, route
        return self.day_eye, self.day_yawn, route

    def close(self):
        if self.night_eye is not None:
            self.night_eye.close()
            self.night_eye = None
        if self.night_yawn is not None:
            self.night_yawn.close()
            self.night_yawn = None
