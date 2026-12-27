"""The step 2 checks' pure helpers: /proc parsing, interleaved passes, concurrent clients."""
import threading
import time

import pytest

from clinical_insights.serve.bench_checks import (
    alternate_passes,
    cpu_seconds_from_stat,
    percentile_ms,
    run_clients,
)


def test_cpu_seconds_reads_utime_and_stime_after_the_process_name():
    # pid (comm) state ppid ... ; utime=250 and stime=50 are fields 14 and 15.
    # The name contains a space and a ')', which a plain split would misread.
    fields = ["S", "1", "1", "1", "0", "-1", "0", "0", "0", "0", "0", "250", "50", "0", "0"]
    stat = "4242 (uv icorn) x) " + " ".join(fields)
    assert cpu_seconds_from_stat(stat, ticks_per_s=100) == pytest.approx(3.0)


def test_alternate_passes_flips_the_order_each_repeat():
    order = []
    calls = {"a": lambda b: order.append("a"), "b": lambda b: order.append("b")}
    out = alternate_passes(calls, [[1]], warmup=1, repeats=3)
    assert order == ["a", "b", "a", "b", "b", "a", "a", "b"]  # warm-up, then AB BA AB
    assert {k: len(v) for k, v in out.items()} == {"a": 3, "b": 3}


def test_run_clients_sends_every_item_once_with_real_concurrency():
    sent, active, peak = [], [0], [0]
    lock = threading.Lock()
    closed = []

    class Sender:
        def __call__(self, item):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.01)
            with lock:
                active[0] -= 1
                sent.append(item)

        def close(self):
            closed.append(1)

    items = list(range(40))
    wall, lat = run_clients(Sender, items, clients=4)
    assert sorted(sent) == items and len(lat) == 40
    assert peak[0] > 1 and len(closed) == 4
    assert wall < 40 * 0.01  # overlapping, not one after another


def test_run_clients_raises_a_client_error():
    def make_call():
        def call(item):
            raise RuntimeError("boom")
        return call

    with pytest.raises(RuntimeError, match="boom"):
        run_clients(make_call, [1, 2, 3], clients=2)


def test_percentile_ms():
    assert percentile_ms([0.5], 95) == 500
    assert percentile_ms([i / 1000 for i in range(1, 101)], 50) == pytest.approx(50.5)
