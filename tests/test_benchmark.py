import time

import pytest

from inspection.benchmark import summarize_latency, time_runs


def test_summarize_latency_known_values():
    times = [80, 50, 10, 60, 90, 40, 20, 30, 70]
    summary = summarize_latency(times)
    assert summary["p5_ms"] == pytest.approx(14)
    assert summary["median_ms"] == pytest.approx(50)
    assert summary["p95_ms"] == pytest.approx(86)
    assert summary["p99_ms"] == pytest.approx(89.2)
    assert summary["n"] == 9


def test_median_ignores_one_slow_run():
    times = [100, 103, 102, 100, 100, 98, 101, 99, 2000, 100]
    summary = summarize_latency(times)
    assert summary["p5_ms"] == pytest.approx(98.45)
    assert summary["median_ms"] == pytest.approx(100)
    assert summary["p95_ms"] == pytest.approx(1146.35)
    assert summary["p99_ms"] == pytest.approx(1829.27)
    assert summary["n"] == 10


def test_empty_list_raises():
    with pytest.raises(ValueError):
        summarize_latency([])


def test_time_runs_call_count():
    calls = []

    def fake():
        calls.append(1)

    times = time_runs(fake, n_warmup=3, n_runs=5)
    assert len(calls) == 8
    assert len(times) == 5


def test_time_runs_excludes_warmup():
    calls = []

    def slow_then_fast():
        calls.append(1)
        if len(calls) <= 2:
            time.sleep(0.2)

    times = time_runs(slow_then_fast, n_warmup=2, n_runs=5)
    assert len(times) == 5
    assert max(times) < 100


def test_time_runs_returns_milliseconds():
    def sleep_20ms():
        time.sleep(0.02)

    times = time_runs(sleep_20ms, n_warmup=0, n_runs=3)
    assert len(times) == 3
    assert min(times) > 10
