"""The HTTP benchmark's pure helpers: batching, timing summary, HTTP-vs-direct check."""
import json
import statistics

import pytest

from clinical_insights.serve.bench_http import compare, dev_items, time_batches


def fake(label):
    return {"label": label, "scores": {"present": 0.7, "absent": 0.2, "uncertain": 0.1}}


def test_time_batches_covers_every_item_once_per_pass():
    calls = []

    def call(batch):
        calls.append(len(batch))
        return [fake("present") for _ in batch]

    items = [{"i": k} for k in range(70)]
    row, out = time_batches(call, items, 32, warmup=1, repeats=2)
    assert calls == [32, 32, 6] * 3          # warm-up + 2 timed passes
    assert len(out) == 70 and row["calls_per_pass"] == 3
    assert len(row["pass_seconds"]) == 2
    assert row["ms_per_entity"] == pytest.approx(
        1000 * statistics.median(row["pass_seconds"]) / 70)
    assert row["call_ms_p95"] >= row["call_ms_p50"] >= 0


def test_compare_counts_label_changes_and_score_gap():
    a = [fake("present"), fake("absent")]
    b = [fake("present"), {"label": "present",
                           "scores": {"present": 0.75, "absent": 0.15, "uncertain": 0.1}}]
    r = compare(a, b)
    assert r["n"] == 2 and r["labels_differ"] == 1
    assert r["max_abs_score_diff"] == pytest.approx(0.05)


def test_dev_items_reads_only_in_scope_dev(tmp_path):
    rows = [{"split": "dev", "in_scope": True, "sentence": "No fever.", "start": 3, "end": 8},
            {"split": "dev", "in_scope": False, "sentence": "x", "start": 0, "end": 1},
            {"split": "train", "in_scope": True, "sentence": "y", "start": 0, "end": 1},
            {"split": "test", "in_scope": True, "sentence": "z", "start": 0, "end": 1}]
    (tmp_path / "maccrobat_context.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert dev_items(tmp_path, 10) == [{"sentence": "No fever.", "start": 3, "end": 8}]
