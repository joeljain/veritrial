"""Per-stage latency and peak memory telemetry context manager."""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class PipelineTelemetry:
    """Tracks stage durations in milliseconds and peak memory in MB."""

    stage_ms: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float = 0.0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        tracemalloc.start()
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.stage_ms[name] = round(self.stage_ms.get(name, 0.0) + elapsed_ms, 3)
            peak_mb = round(peak / (1024 * 1024), 4)
            self.peak_memory_mb = max(self.peak_memory_mb, peak_mb)

    def total_ms(self) -> float:
        return round(sum(self.stage_ms.values()), 3)
