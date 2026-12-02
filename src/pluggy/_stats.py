"""
Thread-safe per-hook call statistics.

The call path only takes two monotonic timestamps and hands the elapsed
duration to a :class:`HookStatsRecorder`. All aggregation happens inside the
recorder under a lock, so concurrent calls never lose counts. Readers always
receive immutable :class:`HookCallStats` snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Final
from typing import final


@final
@dataclass(frozen=True, slots=True)
class HookCallStats:
    """An immutable point-in-time snapshot of one hook's call statistics.

    Durations are measured in seconds with ``time.perf_counter``.

    :param name: Name of the hook these statistics belong to.
    :param call_count: Number of calls recorded for the hook.
    :param total_time: Sum of the durations of all recorded calls, in seconds.
    :param max_time: Duration of the longest recorded call, in seconds.
    :param last_time: Duration of the most recently recorded call, in seconds.
    """

    name: str
    call_count: int
    total_time: float
    max_time: float
    last_time: float


class _HookCallAccumulator:
    """Mutable per-hook counters. Only touched while holding the recorder lock."""

    __slots__ = ("call_count", "last_time", "max_time", "total_time")

    def __init__(self) -> None:
        self.call_count = 0
        self.total_time = 0.0
        self.max_time = 0.0
        self.last_time = 0.0

    def record(self, elapsed: float) -> None:
        self.call_count += 1
        self.total_time += elapsed
        self.max_time = max(self.max_time, elapsed)
        self.last_time = elapsed

    def snapshot(self, name: str) -> HookCallStats:
        return HookCallStats(
            name=name,
            call_count=self.call_count,
            total_time=self.total_time,
            max_time=self.max_time,
            last_time=self.last_time,
        )


class HookStatsRecorder:
    """Aggregates call durations per hook name in a thread-safe way."""

    __slots__ = ("_accumulators", "_lock")

    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._accumulators: Final[dict[str, _HookCallAccumulator]] = {}

    def record(self, hook_name: str, elapsed: float) -> None:
        """Record one finished call of ``hook_name`` with ``elapsed`` seconds."""
        with self._lock:
            accumulator = self._accumulators.get(hook_name)
            if accumulator is None:
                accumulator = _HookCallAccumulator()
                self._accumulators[hook_name] = accumulator
            accumulator.record(elapsed)

    def snapshot(self, hook_name: str) -> HookCallStats | None:
        """Return an immutable snapshot for one hook, or ``None`` if unknown."""
        with self._lock:
            accumulator = self._accumulators.get(hook_name)
            if accumulator is None:
                return None
            return accumulator.snapshot(hook_name)

    def snapshots(self) -> dict[str, HookCallStats]:
        """Return immutable snapshots for every hook that has been called."""
        with self._lock:
            return {
                hook_name: accumulator.snapshot(hook_name)
                for hook_name, accumulator in self._accumulators.items()
            }
