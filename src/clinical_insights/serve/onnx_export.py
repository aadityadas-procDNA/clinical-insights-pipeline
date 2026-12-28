"""Phase 6 step 3: export the context models to ONNX, verify them on dev, benchmark them
against PyTorch on a CPU (docs/serving_plan.md, "ONNX Runtime experiment").

    python -m clinical_insights.serve.onnx_export run --data DIR --out DIR \\
        [--models teacher,student] [--threads 4] [--n 256] [--repeats 5]

For each model:
  1. Export. The PyTorch model, loaded from the Hub at its pinned commit, is traced by
     torch.onnx.export (the torch.export-based exporter) into model.onnx, with batch size and
     sequence length left free. The example input has batch 2: an example of batch 1 would let
     the exporter fix that dimension to 1.
  2. Verify on all dev examples (1,748), both engines at batch 32 on this machine: labels
     changed must be <= 2 (fixed in the plan before any ONNX number existed); the largest
     probability difference and both engines' dev macro-F1 are reported. A model that fails is
     not used.
  3. Speed: the same 256 dev examples as step 2, batch sizes 1, 2, 4, 8, 16, 32, full predict
     (tokenise, model, softmax) for both engines. PyTorch and ONNX Runtime passes alternate in
     one process (A B, B A, ...): the step 2 checks found that separate processes on Kaggle can
     differ by about 15% for the same work, so only side-by-side passes are compared.
  4. Memory: each engine alone in a fresh process (load, then one pass at batch 32): resident
     memory once loaded and at peak.
Then the decision rule from the plan: ONNX Runtime becomes the default engine if the teacher
passes verification and its batch-1 median is lower than PyTorch's.

The test split is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from clinical_insights.serve.bench_checks import alternate_passes, environment, ms_per_entity
from clinical_insights.serve.bench_http import compare, dev_items, proc_status_mb
from clinical_insights.serve.settings import MODELS

SWEEP = (1, 2, 4, 8, 16, 32)
MAX_LABELS_CHANGED = 2


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pytorch(name: str, local_path: str | None = None):
    from clinical_insights.context.model import ContextClassifier

    repo, revision = MODELS[name]
    return (ContextClassifier.load(local_path, device="cpu") if local_path
            else ContextClassifier.load(repo, revision=revision, device="cpu"))


def export_model(clf, out: Path, *, source: dict) -> dict:
    """Write model.onnx, config.json, onnx.json and the tokenizer for a ContextClassifier."""
    import onnx
    import torch

    out.mkdir(parents=True, exist_ok=True)
    tok = clf.tokenizer
    ids = torch.full((2, 8), tok.cls_token_id, dtype=torch.long)
    mask = torch.ones_like(ids)
    e_index = torch.tensor([1, 2])
    batch = torch.export.Dim("batch", min=1, max=1024)
    seq = torch.export.Dim("seq", min=2, max=clf.max_length)
    torch.onnx.export(
        clf.model.eval(), (ids, mask, e_index), str(out / "model.onnx"), dynamo=True,
        input_names=["input_ids", "attention_mask", "e_index"], output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq},
                        "e_index": {0: batch}})
    tok.save_pretrained(out)
    (out / "config.json").write_text(json.dumps(clf.config, indent=1) + "\n", encoding="utf-8")
    graph = onnx.load(str(out / "model.onnx"), load_external_data=False)
    info = {**source, "exporter": "torch.onnx.export(dynamo=True)", "torch": torch.__version__,
            "onnx": onnx.__version__,
            "opset": next(o.version for o in graph.opset_import if o.domain in ("", "ai.onnx")),
            # the PyTorch model's count, so /models reports the same number for both engines
            "parameters": sum(p.numel() for p in clf.model.parameters()),
            # the exporter may put the weights in model.onnx.data next to the graph: hash both
            "sha256": {f.name: sha256(f) for f in sorted(out.glob("model.onnx*"))},
            "model_mb": sum(f.stat().st_size for f in out.glob("model.onnx*")) / 2**20,
            "files": sorted({"onnx.json", *(p.name for p in out.iterdir())})}
    (out / "onnx.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return info


def export(name: str, out: Path, *, local_path: str | None = None) -> dict:
    repo, revision = MODELS[name]
    clf = load_pytorch(name, local_path)
    return export_model(clf, out, source={"name": name, "repo": repo,
                                          "revision": None if local_path else revision})


def verify(pt, ox, dev: list[dict]) -> dict:
    """Both engines on every dev example at batch 32: label changes, probability gap, F1."""
    from clinical_insights.context.metrics import report

    items = [{"sentence": x["sentence"], "start": x["start"], "end": x["end"]} for x in dev]
    p, o = pt.predict(items, batch_size=32), ox.predict(items, batch_size=32)
    gold = [x["label"] for x in dev]
    check = compare(o, p)
    changed = [{"id": x["id"], "pytorch": a["label"], "onnx": b["label"],
                "pytorch_scores": a["scores"], "onnx_scores": b["scores"]}
               for x, a, b in zip(dev, p, o, strict=True) if a["label"] != b["label"]]
    return {"n": len(dev), "labels_changed": check["labels_differ"],
            "max_abs_prob_diff": check["max_abs_score_diff"],
            "passed": check["labels_differ"] <= MAX_LABELS_CHANGED,
            "max_labels_changed_allowed": MAX_LABELS_CHANGED, "changed": changed,
            "dev_macro_f1": {"pytorch": report(gold, [a["label"] for a in p])["macro_f1"],
                             "onnx": report(gold, [b["label"] for b in o])["macro_f1"]}}


def prepare(name: str, out: Path, dev: list[dict], *, threads: int,
            local_path: str | None = None) -> dict:
    """The folder that gets published to the Hub (onnx/ in the model's repo): exported from
    the pinned Hub commit, then verified on dev from the files on disk. verification.json is
    written next to the model, so the published folder carries its own evidence. Raises if
    verification fails: a failing export is never published."""
    import onnxruntime

    from clinical_insights.serve.onnx_model import OnnxClassifier

    info = export(name, out, local_path=local_path)
    ver = verify(load_pytorch(name, local_path), OnnxClassifier.load(out, threads=threads), dev)
    record = {"model": name, "repo": info["repo"], "source_revision": info["revision"],
              "sha256": info["sha256"], "onnxruntime": onnxruntime.__version__,
              "git_commit": os.environ.get("GIT_COMMIT"), "split": "dev", **ver}
    (out / "verification.json").write_text(json.dumps(record, indent=1) + "\n",
                                           encoding="utf-8")
    if not ver["passed"]:
        raise RuntimeError(f"{name}: {ver['labels_changed']} dev labels changed "
                           f"(allowed {MAX_LABELS_CHANGED}); not publishable")
    return record


def speed(pt, ox, items: list[dict], *, warmup: int, repeats: int,
          batch_sizes=SWEEP) -> dict:
    rows = {}
    for bs in batch_sizes:
        batches = [items[k:k + bs] for k in range(0, len(items), bs)]
        passes = alternate_passes({"pytorch": lambda b, bs=bs: pt.predict(b, batch_size=bs),
                                   "onnx": lambda b, bs=bs: ox.predict(b, batch_size=bs)},
                                  batches, warmup=warmup, repeats=repeats)
        p_ms = ms_per_entity(passes["pytorch"], len(items))
        o_ms = ms_per_entity(passes["onnx"], len(items))
        rows[f"batch{bs}"] = {
            "pytorch_ms_per_entity": p_ms, "onnx_ms_per_entity": o_ms,
            "pytorch_over_onnx": p_ms / o_ms,
            # each repeat ran both engines back to back: count the repeats ONNX won
            "onnx_faster_in_repeats": sum(o < p for o, p in zip(passes["onnx"],
                                                                passes["pytorch"],
                                                                strict=True)),
            "pass_seconds": passes,
            "outputs": compare(ox.predict(items, batch_size=bs), pt.predict(items, batch_size=bs))}
        print(f"  batch {bs:2d}: PyTorch {p_ms:6.1f}, ONNX Runtime {o_ms:6.1f} ms/entity "
              f"(x{p_ms / o_ms:.2f})", flush=True)
    return rows


def memory(engine: str, name: str, onnx_dir: Path, data: Path, *, threads: int, n: int) -> dict:
    """One engine alone in this (fresh) process: memory once loaded and at peak."""
    items = dev_items(data, n)
    before = proc_status_mb("self", "VmRSS")
    if engine == "pytorch":
        import torch
        torch.set_num_threads(threads)
        clf = load_pytorch(name)
    else:
        from clinical_insights.serve.onnx_model import OnnxClassifier
        clf = OnnxClassifier.load(onnx_dir, threads=threads)
    ready = proc_status_mb("self", "VmRSS")
    clf.predict(items, batch_size=32)
    return {"engine": engine, "rss_before_mb": before, "rss_ready_mb": ready,
            "peak_rss_mb": proc_status_mb("self", "VmHWM"),
            "torch_imported": "torch" in sys.modules}


def decide(models: dict) -> dict:
    """The plan's rule, applied to the teacher."""
    t = models.get("teacher")
    if t is None:
        return {"rule": "teacher not measured", "onnx_default": None}
    passed = t["verify"]["passed"]
    b1 = t["speed"]["batch1"]
    faster = b1["onnx_ms_per_entity"] < b1["pytorch_ms_per_entity"]
    return {"rule": "ONNX Runtime is the default engine if the teacher passes verification "
                    "(<= 2 dev labels changed) and its batch-1 median ms per entity is lower "
                    "than PyTorch's",
            "teacher_passed_verification": passed, "teacher_onnx_faster_at_batch1": faster,
            "onnx_default": passed and faster}


def run(data: Path, out: Path, *, models: tuple[str, ...], threads: int, n: int,
        repeats: int, warmup: int = 1) -> dict:
    import torch

    from clinical_insights.context.train import load_split
    from clinical_insights.serve.onnx_model import OnnxClassifier

    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    items, dev = dev_items(data, n), load_split(data, "dev")
    result = {"environment": None, "n_speed_examples": len(items), "n_dev": len(dev),
              "warmup": warmup, "repeats": repeats, "batch_sizes": list(SWEEP),
              "threads": threads, "git_commit": os.environ.get("GIT_COMMIT"), "models": {}}
    for name in models:
        folder = out / "models" / name
        print(f"[{name}] export", flush=True)
        info = export(name, folder)
        pt, ox = load_pytorch(name), OnnxClassifier.load(folder, threads=threads)
        print(f"[{name}] verify on dev", flush=True)
        ver = verify(pt, ox, dev)
        print(f"[{name}] labels changed {ver['labels_changed']} (allowed "
              f"{MAX_LABELS_CHANGED}), max prob diff {ver['max_abs_prob_diff']:.2e}", flush=True)
        print(f"[{name}] speed", flush=True)
        spd = speed(pt, ox, items, warmup=warmup, repeats=repeats)
        del pt, ox
        mem = {}
        for engine in ("pytorch", "onnx"):
            line = subprocess.check_output(
                [sys.executable, "-m", "clinical_insights.serve.onnx_export", "memory",
                 "--engine", engine, "--model", name, "--onnx-dir", str(folder),
                 "--data", str(data), "--threads", str(threads), "--n", str(n)],
                text=True).strip().splitlines()[-1]
            mem[engine] = json.loads(line)
        result["models"][name] = {"export": info, "verify": ver, "speed": spd, "memory": mem}
        result["decision"] = decide(result["models"])
        (out / "onnx.json").write_text(json.dumps(result, indent=1) + "\n")  # partial results
    result["environment"] = {**environment(threads), "onnxruntime": _ort_version()}
    (out / "onnx.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["decision"]), flush=True)
    return result


def _ort_version() -> str:
    import onnxruntime
    return onnxruntime.__version__


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="export, verify, speed and memory for each model")
    r.add_argument("--models", default="teacher,student")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--warmup", type=int, default=1)
    e = sub.add_parser("export", help="export one model")
    e.add_argument("--model", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--local-path", help="a local PyTorch model folder instead of the Hub")
    pr = sub.add_parser("prepare", help="export + verify the folders to publish on the Hub")
    pr.add_argument("--models", default="teacher,student")
    pr.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("memory", help="internal: one engine alone, JSON on stdout")
    m.add_argument("--engine", choices=["pytorch", "onnx"], required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--onnx-dir", type=Path, required=True)
    for s in (r, m, pr):
        s.add_argument("--data", type=Path, required=True)
        s.add_argument("--threads", type=int, default=4)
        s.add_argument("--n", type=int, default=256, help="dev examples timed")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args.data, args.out, models=tuple(args.models.split(",")), threads=args.threads,
            n=args.n, repeats=args.repeats, warmup=args.warmup)
    elif args.cmd == "prepare":
        import torch

        from clinical_insights.context.train import load_split
        torch.set_num_threads(args.threads)
        dev = load_split(args.data, "dev")
        for name in args.models.split(","):
            r = prepare(name, args.out / name, dev, threads=args.threads)
            print(json.dumps({k: r[k] for k in ("model", "source_revision", "labels_changed",
                                                "max_abs_prob_diff", "passed")}), flush=True)
    elif args.cmd == "export":
        print(json.dumps(export(args.model, args.out, local_path=args.local_path)))
    else:
        print(json.dumps(memory(args.engine, args.model, args.onnx_dir, args.data,
                                threads=args.threads, n=args.n)))


if __name__ == "__main__":
    main()
