"""Per-session feedback control for SimulStreaming beam search."""

import math
from dataclasses import dataclass


@dataclass
class AdaptiveBeamController:
    """Adjust one beam at a time after sustained speech inference delay."""

    min_beams: int
    """Smallest permitted decoder beam count."""

    max_beams: int
    """Largest permitted decoder beam count."""

    target_latency_s: float
    """Desired delay behind processed speech in seconds."""

    current_beams: int
    """Current beam count for this session."""

    smoothed_lag_s: float | None = None
    """Exponential moving average of observed speech lag in seconds."""

    high_count: int = 0
    """Consecutive observations above the upper tolerance boundary."""

    low_count: int = 0
    """Consecutive observations below the lower tolerance boundary."""

    observations_since_change: int = 0
    """Speech inferences completed since the previous beam change."""

    last_change_at_s: float = float("-inf")
    """Monotonic time of the previous beam change in seconds."""

    def __post_init__(self) -> None:
        """Validate the beam range and latency target.

        Example:
            ``AdaptiveBeamController(1, 5, 2.0, 5)``
        """
        if self.min_beams < 1 or self.max_beams < self.min_beams:
            raise ValueError("adaptive beam range is invalid")
        if not self.min_beams <= self.current_beams <= self.max_beams:
            raise ValueError("current_beams is outside the adaptive range")
        if not math.isfinite(self.target_latency_s) or self.target_latency_s <= 0:
            raise ValueError("target_latency_s must be finite and positive")

    def observe(self, lag_s: float, now_s: float) -> int:
        """Return the beam count after one completed speech inference.

        Args:
            lag_s: Wall-clock delay behind the processed audio in seconds.
            now_s: Monotonic observation time in seconds.

        Returns:
            Current beam count, changed by at most one.

        Example:
            ``controller.observe(3.0, 10.0)``
        """
        if not math.isfinite(lag_s) or lag_s < 0:
            raise ValueError("lag_s must be finite and non-negative")
        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")

        self.smoothed_lag_s = (
            lag_s if self.smoothed_lag_s is None
            else 0.35 * lag_s + 0.65 * self.smoothed_lag_s
        )
        self.observations_since_change += 1
        tolerance_s = max(0.2, 0.15 * self.target_latency_s)
        if self.smoothed_lag_s > self.target_latency_s + tolerance_s:
            self.high_count += 1
            self.low_count = 0
        elif self.smoothed_lag_s < self.target_latency_s - tolerance_s:
            self.low_count += 1
            self.high_count = 0
        else:
            self.high_count = self.low_count = 0

        if self.observations_since_change < 4 or now_s - self.last_change_at_s < 2.0:
            return self.current_beams
        if self.high_count >= 3 and self.current_beams > self.min_beams:
            self.current_beams -= 1
        elif self.low_count >= 5 and self.current_beams < self.max_beams:
            self.current_beams += 1
        else:
            return self.current_beams
        self.high_count = self.low_count = self.observations_since_change = 0
        self.last_change_at_s = now_s
        return self.current_beams
