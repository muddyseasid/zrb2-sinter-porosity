"""Resource-budget guard enforcing the production 1000-blank time/memory ceiling."""

from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from zrb2_sinter_porosity.resume_reconcile.contracts import (
    BUDGET_EXCEEDED,
    BUDGET_WITHIN_LIMIT,
    ResourceBudget,
)


class ResourceBudgetGuard:
    """Wraps a measured work block and compares its footprint against a hard budget.

    The clock and memory tracer are injectable so tests can run deterministically
    without depending on wall-clock jitter.
    """

    def __init__(
        self,
        budget: ResourceBudget,
        clock: Callable[[], float] | None = None,
        memory_tracer: Any | None = None,
    ) -> None:
        self._budget = budget
        self._clock = clock or time.perf_counter
        self._tracer = memory_tracer or tracemalloc

    @property
    def budget(self) -> ResourceBudget:
        return self._budget

    @contextmanager
    def measure(self) -> Iterator[dict[str, Any]]:
        started_tracing_here = False
        if not self._tracer.is_tracing():
            self._tracer.start()
            started_tracing_here = True
        else:
            self._tracer.reset_peak()
        t0 = self._clock()
        record: dict[str, Any] = {
            "seconds": 0.0,
            "peak_memory_kib": 0.0,
            "budget_status": BUDGET_WITHIN_LIMIT,
            "budget_detail": {},
        }
        try:
            yield record
        finally:
            elapsed = max(self._clock() - t0, 0.0)
            _, peak_bytes = self._tracer.get_traced_memory()
            if started_tracing_here:
                self._tracer.stop()
            peak_kib = peak_bytes / 1024.0
            detail = self._budget.headroom_for(elapsed, peak_kib)
            record["seconds"] = elapsed
            record["peak_memory_kib"] = peak_kib
            record["budget_detail"] = detail
            record["budget_status"] = BUDGET_WITHIN_LIMIT if detail["within_budget"] else BUDGET_EXCEEDED
