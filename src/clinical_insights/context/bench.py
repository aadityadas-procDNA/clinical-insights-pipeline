"""Phase 5, experiment E: int8 dynamic quantisation and CPU speed.

    # CPU speed and size of each architecture, fp32 and int8 (one subprocess per
    # measurement, so peak memory is clean)
    python -m clinical_insights.context.bench speed --data DIR --out FILE [--threads 4]
    # accuracy of a saved classifier (folder, or Hub id + --revision) on dev, fp32 vs int8
    python -m clinical_insights.context.bench int8-check --model DIR --data DIR --out FILE

Speed does not depend on the weights, only on the architecture and the input
lengths, so `speed` builds each model from its config with random weights: no
trained student, no 440 MB downloads (configs and tokenizers only). Each model gets
its own tokenizer, so a vocabulary that splits medical words into more pieces pays
for it in sequence length, as it would in use.

int8 dynamic quantisation stores the weights of every linear layer as 8-bit
integers plus a scale, and quantises activations on the fly, so it needs no
calibration data. Embeddings stay in float32. It uses torch.ao.quantization's
quantize_dynamic, which PyTorch has deprecated in favour of torchao; it still runs
on the torch versions used here (2.11 on Kaggle, 2.16 locally).

Timing protocol (docs/distillation_plan.md): fixed thread count, one warm-up pass,
then the median of repeated passes over the same examples, at batch 1 and batch 32.
The test split is never read here.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

PUBMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
# name -> (Hub id of the architecture config and tokenizer, encoder layers or None for all)
ARCHS = {
    "teacher": (PUBMEDBERT, None),
    "pubmedbert6l": (PUBMEDBERT, 6),
    "minilm": ("nreimers/MiniLM-L6-H384-uncased", None),
    "tinybiobert": ("nlpie/tiny-biobert", None),
}


def quantize_int8(model):
    """A copy of `model` with every nn.Linear replaced by a dynamically quantised int8 one."""
    import copy

    import torch
    from torch import nn

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", UserWarning)
        from torch.ao.quantization import quantize_dynamic
        return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def state_bytes(model) -> int:
    """Size of the serialised weights (torch.save of the state dict): comparable for fp32
    and int8, whose packed weights safetensors cannot store."""
    import torch

    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.save(model.state_dict(), buf)
    return buf.tell()


def sample(examples: Sequence[dict], n: int) -> list[dict]:
    """n examples spread evenly over the list (deterministic; keeps the length mix)."""
    if n >= len(examples):
        return list(examples)
    step = len(examples) / n
    return [examples[int(i * step)] for i in range(n)]


def make_batches(tokenizer, examples, batch_size: int, max_length: int = 192):
    """(input_ids, attention_mask, e_index) tensors, in example order, padded per batch."""
    import torch

    from clinical_insights.context.inputs import encode

    enc = [encode(tokenizer, x["sentence"], x["start"], x["end"], max_length) for x in examples]
    out = []
    for k in range(0, len(enc), batch_size):
        chunk = enc[k:k + batch_size]
        width = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for r, e in enumerate(chunk):
            ids[r, :len(e["input_ids"])] = torch.tensor(e["input_ids"])
            mask[r, :len(e["input_ids"])] = 1
        out.append((ids, mask, torch.tensor([e["e_index"] for e in chunk])))
    return out, sum(len(e["input_ids"]) for e in enc) / len(enc)


def time_passes(model, batches, *, warmup: int = 1, repeats: int = 5) -> list[float]:
    """Seconds per full pass over `batches`, one value per timed repeat."""
    import torch

    model.eval()
    times = []
    with torch.inference_mode():
        for r in range(warmup + repeats):
            t0 = time.perf_counter()
            for ids, mask, e_idx in batches:
                model(ids, mask, e_idx)
            if r >= warmup:
                times.append(time.perf_counter() - t0)
    return times


def random_classifier(name: str):
    """(classifier with random weights, tokenizer with markers) for an ARCHS entry."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from clinical_insights.context.inputs import E_END, E_START
    from clinical_insights.context.model import MarkerClassifier

    hub_id, layers = ARCHS[name]
    tok = AutoTokenizer.from_pretrained(hub_id)
    tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    cfg = AutoConfig.from_pretrained(hub_id, vocab_size=len(tok))
    if layers:
        cfg.num_hidden_layers = layers
    encoder = AutoModel.from_config(cfg)
    encoder.pooler = None  # never read by the classifier; not part of the deployed model
    return MarkerClassifier(encoder).eval(), tok


def _proc_status_mb(field: str) -> float | None:
    """VmRSS (current) or VmHWM (peak) resident memory in MB; Linux only."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def measure(model, tokenizer, examples, *, batch_sizes=(1, 32), warmup=1, repeats=5,
            max_length=192) -> dict:
    """Speed and size of one model on `examples` (CPU, current thread setting). `params`
    counts nn.Parameters, so after int8 it misses the packed Linear weights: count first."""
    out = {"params": sum(p.numel() for p in model.parameters()),
           "weights_mb": state_bytes(model) / 2**20, "n_examples": len(examples)}
    for bs in batch_sizes:
        batches, mean_tokens = make_batches(tokenizer, examples, bs, max_length)
        times = time_passes(model, batches, warmup=warmup, repeats=repeats)
        med = statistics.median(times)
        out[f"batch{bs}"] = {"ms_per_entity": 1000 * med / len(examples),
                             "entities_per_s": len(examples) / med,
                             "pass_seconds": times}
        out["mean_tokens"] = mean_tokens
    return out


def speed_one(name: str, precision: str, data: Path, *, n: int, threads: int,
              repeats: int) -> dict:
    """One (architecture, precision) measurement; run in its own process by `speed`."""
    import torch

    from clinical_insights.context.train import load_split

    torch.set_num_threads(threads)
    rss_before = _proc_status_mb("VmRSS")
    model, tok = random_classifier(name)
    params = sum(p.numel() for p in model.parameters())  # before int8, which packs Linear
    if precision == "int8":
        model = quantize_int8(model)
    elif precision != "fp32":
        raise ValueError(f"precision must be fp32 or int8, not {precision}")
    res = measure(model, tok, sample(load_split(data, "dev"), n), repeats=repeats)
    res["params"] = params
    peak = _proc_status_mb("VmHWM")
    cfg = model.encoder.config
    return {"arch": name, "hub_id": ARCHS[name][0], "layers": cfg.num_hidden_layers,
            "hidden": cfg.hidden_size, "precision": precision, **res,
            "rss_before_model_mb": rss_before, "peak_rss_mb": peak,
            "peak_minus_before_mb": None if peak is None or rss_before is None
            else peak - rss_before}


def environment(threads: int) -> dict:
    import torch
    import transformers

    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "threads": threads,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "quantized_engine":
            torch.backends.quantized.engine}


def speed(data: Path, out: Path, *, archs=tuple(ARCHS), threads: int = 4, n: int = 256,
          repeats: int = 5) -> dict:
    rows = []
    for name in archs:
        for precision in ("fp32", "int8"):
            cmd = [sys.executable, "-m", "clinical_insights.context.bench", "speed-one",
                   "--arch", name, "--precision", precision, "--data", str(data),
                   "--n", str(n), "--threads", str(threads), "--repeats", str(repeats)]
            line = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            row = json.loads(line)
            rows.append(row)
            print(f"{name:13s} {precision}: {row['batch1']['ms_per_entity']:.2f} ms/entity at "
                  f"batch 1, {row['batch32']['ms_per_entity']:.2f} at batch 32, "
                  f"{row['weights_mb']:.0f} MB, peak RSS {row['peak_rss_mb']}", flush=True)
    result = {"environment": environment(threads), "n_examples": n, "repeats": repeats,
              "warmup": 1, "note": "random weights: speed depends on architecture only",
              "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


def int8_check(model_dir: Path | str, data: Path, out: Path, *, threads: int = 4,
               revision: str | None = None) -> dict:
    """fp32 vs int8 dev accuracy of a saved classifier, on CPU. Writes both prediction
    sets next to `out` so the final test can reuse exactly these models. model_dir may be
    a Hub repo id (with `revision`), e.g. the published teacher."""
    import torch

    from clinical_insights.context import LABELS
    from clinical_insights.context.distill import logits_for
    from clinical_insights.context.metrics import report
    from clinical_insights.context.model import ContextClassifier
    from clinical_insights.context.train import load_split

    torch.set_num_threads(threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    clf = ContextClassifier.load(model_dir, revision=revision, device="cpu")
    dev = load_split(data, "dev")
    gold = [x["label"] for x in dev]
    models = {"fp32": clf.model, "int8": quantize_int8(clf.model)}
    result = {"model_dir": str(model_dir), "revision": revision, "n": len(dev),
              "environment": environment(threads)}
    probs = {}
    for prec, m in models.items():
        logits = logits_for(m, clf.tokenizer, dev, clf.max_length, torch.device("cpu"))
        p = torch.tensor(logits).softmax(-1)
        probs[prec] = p
        preds = [LABELS[i] for i in p.argmax(-1).tolist()]
        result[prec] = {"dev": report(gold, preds), "weights_mb": state_bytes(m) / 2**20}
        with (out.parent / f"{out.stem}_{prec}_dev_predictions.jsonl").open("w") as f:
            for x, pred, lg in zip(dev, preds, logits, strict=True):
                f.write(json.dumps({"id": x["id"], "pred": pred, "logits": lg}) + "\n")
    diff = (probs["fp32"] - probs["int8"]).abs()
    result["agreement"] = {
        "same_label": int((probs["fp32"].argmax(-1) == probs["int8"].argmax(-1)).sum()),
        "max_abs_prob_diff": float(diff.max()), "mean_abs_prob_diff": float(diff.mean())}
    result["macro_f1_int8_minus_fp32"] = (result["int8"]["dev"]["macro_f1"]
                                          - result["fp32"]["dev"]["macro_f1"])
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("speed", help="all architectures, fp32 and int8, one process each")
    sp.add_argument("--data", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--archs", default=",".join(ARCHS))
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--n", type=int, default=256, help="dev examples timed")
    sp.add_argument("--repeats", type=int, default=5)
    one = sub.add_parser("speed-one", help="internal: one measurement, JSON on stdout")
    one.add_argument("--arch", choices=list(ARCHS), required=True)
    one.add_argument("--precision", choices=["fp32", "int8"], required=True)
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--n", type=int, default=256)
    one.add_argument("--threads", type=int, default=4)
    one.add_argument("--repeats", type=int, default=5)
    ic = sub.add_parser("int8-check", help="fp32 vs int8 dev accuracy of a saved classifier")
    ic.add_argument("--model", required=True, help="model folder or Hub repo id")
    ic.add_argument("--revision", help="Hub revision (commit) when --model is a repo id")
    ic.add_argument("--data", type=Path, required=True)
    ic.add_argument("--out", type=Path, required=True)
    ic.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == "speed":
        speed(args.data, args.out, archs=args.archs.split(","), threads=args.threads,
              n=args.n, repeats=args.repeats)
    elif args.cmd == "speed-one":
        print(json.dumps(speed_one(args.arch, args.precision, args.data, n=args.n,
                                   threads=args.threads, repeats=args.repeats)))
    else:
        model = Path(args.model) if Path(args.model).is_dir() else args.model
        r = int8_check(model, args.data, args.out, threads=args.threads,
                       revision=args.revision)
        print(f"dev macro-F1 fp32 {r['fp32']['dev']['macro_f1']:.4f}, int8 "
              f"{r['int8']['dev']['macro_f1']:.4f}; same label {r['agreement']['same_label']}"
              f"/{r['n']}; weights {r['fp32']['weights_mb']:.0f} MB -> "
              f"{r['int8']['weights_mb']:.0f} MB")


if __name__ == "__main__":
    main()
