"""
Inference metrics collection and reporting.

Tracks:
  - Request throughput (requests/sec)
  - Token throughput (tokens/sec)
  - Time to first token (TTFT) — latency until first token is generated
  - End-to-end latency
  - Batch utilization
  - Queue depth over time
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class RequestMetric:
    request_id: str
    arrival_time: float
    ttft: Optional[float] = None
    finish_time: Optional[float] = None
    output_tokens: int = 0


class InferenceMetrics:
    """Collects and aggregates inference performance metrics."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self._request_count = 0
        self._completed_count = 0
        self._total_output_tokens = 0
        self._ttfts: Deque[float] = deque(maxlen=window_size)
        self._latencies: Deque[float] = deque(maxlen=window_size)
        self._throughputs: Deque[float] = deque(maxlen=window_size)
        self._batch_sizes: Deque[int] = deque(maxlen=window_size)
        self._step_times: Deque[float] = deque(maxlen=window_size)
        self._start_time = time.time()
        self._pending: Dict[str, float] = {}  # request_id -> arrival_time

    def record_request_arrival(self) -> None:
        self._request_count += 1

    def record_ttft(self, request_id: str, ttft: float) -> None:
        self._ttfts.append(ttft)

    def record_completion(self, output_tokens: int, latency: float) -> None:
        self._completed_count += 1
        self._total_output_tokens += output_tokens
        self._latencies.append(latency)

    def record_step(self, batch_size: int, step_time: float) -> None:
        self._batch_sizes.append(batch_size)
        self._step_times.append(step_time)
        if step_time > 0:
            self._throughputs.append(batch_size / step_time)

    def _avg(self, values: Deque[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def _p50(self, values: Deque[float]) -> float:
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        return sorted_vals[len(sorted_vals) // 2]

    def _p99(self, values: Deque[float]) -> float:
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        idx = int(len(sorted_vals) * 0.99)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    def summary(self) -> dict:
        elapsed = time.time() - self._start_time
        return {
            "uptime_seconds": round(elapsed, 2),
            "total_requests": self._request_count,
            "completed_requests": self._completed_count,
            "total_output_tokens": self._total_output_tokens,
            "request_throughput_rps": round(
                self._completed_count / elapsed if elapsed > 0 else 0, 2
            ),
            "token_throughput_tps": round(
                self._total_output_tokens / elapsed if elapsed > 0 else 0, 2
            ),
            "ttft_avg_ms": round(self._avg(self._ttfts) * 1000, 2),
            "ttft_p99_ms": round(self._p99(self._ttfts) * 1000, 2),
            "latency_avg_ms": round(self._avg(self._latencies) * 1000, 2),
            "latency_p50_ms": round(self._p50(self._latencies) * 1000, 2),
            "latency_p99_ms": round(self._p99(self._latencies) * 1000, 2),
            "avg_batch_size": round(self._avg(self._batch_sizes), 2),
            "avg_step_time_ms": round(self._avg(self._step_times) * 1000, 2),
        }
