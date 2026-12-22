"""Knowledge distillation (phase 5): loss, document folds, layer truncation, the
training loop shared by fold teachers and students, and teacher-signal checks.

    # step 0 (Kaggle GPU): teacher logits on train, in-sample and out-of-fold
    python -m clinical_insights.context.distill teacher-signal --data DIR --out DIR
    # locally: diagnostics of those logits -> results/distill/teacher_signal.json
    python -m clinical_insights.context.distill report-signal --teacher-dir DIR
    # students (Kaggle GPU): one per (arm, seed); arms gold / insample / oof
    python -m clinical_insights.context.distill train-student --data DIR --out DIR
        --teacher-dir DIR --student HUB_ID [--keep-layers 0,2,4,6,8,10] --tag NAME
        [--save-model]   # also save the kept weights: OUT/distill/<tag>/model/<arm>_seed<s>/

Distillation loss, for one batch (see docs/distillation_plan.md):

    alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T))
      + (1 - alpha) * cross_entropy(student, gold)

KL measures how far the student's label distribution is from the teacher's.
Dividing logits by T > 1 flattens both, so the small probabilities the teacher
gives the labels it did not pick ("dark knowledge") carry weight. The gradient
of the KL term shrinks like 1/T^2 (a 1/T from each softmax), so multiplying by
T^2 keeps it on the same scale as the cross-entropy whatever T is.

Out-of-fold logits: the training documents are split into k folds; teacher k is
trained on the other folds with the published recipe frozen and labels only
fold k, which it never saw. Every training example then has a teacher opinion
formed the way a prediction on new text is, instead of one shaped by having
fitted that very example. The test split is never read here.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from clinical_insights.context import LABELS

LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


# ---------------------------------------------------------------- loss

def distill_loss(student_logits, teacher_logits, gold, *, temperature: float, alpha: float):
    """alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE(gold). alpha = 0 is
    plain fine-tuning; teacher_logits may then be None."""
    import torch.nn.functional as F

    if not 0.0 <= alpha <= 1.0 or temperature <= 0:
        raise ValueError("need 0 <= alpha <= 1 and temperature > 0")
    s = student_logits.float()  # losses in float32 even under mixed precision
    ce = F.cross_entropy(s, gold)
    if alpha == 0.0:
        return ce
    t = temperature
    kl = F.kl_div(F.log_softmax(s / t, dim=-1), F.log_softmax(teacher_logits.float() / t, dim=-1),
                  log_target=True, reduction="batchmean")
    return alpha * t * t * kl + (1.0 - alpha) * ce


# ---------------------------------------------------------------- folds

def document_folds(examples: Sequence[dict], k: int = 5, seed: int = 0) -> dict[str, int]:
    """Assign every document to one of k folds (doc_id -> fold).

    Whole documents, because sentences of one case report share author, style and
    annotator: splitting a report across folds would let a teacher see near-copies of
    the examples it is asked to judge. Rare labels are balanced greedily: documents
    are placed most-'uncertain'-first (then most-'absent'), each into the fold with
    the fewest 'uncertain', then 'absent', then examples so far, counting a label
    only if the document has it (otherwise every document without 'uncertain' would
    pile into the one fold with the fewest). Ties among documents are broken by a
    seeded shuffle, so the split is reproducible.
    """
    per_doc: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for x in examples:
        per_doc[x["doc_id"]][x["label"]] += 1
    docs = sorted(per_doc)
    random.Random(seed).shuffle(docs)
    docs.sort(key=lambda d: (-per_doc[d]["uncertain"], -per_doc[d]["absent"]))  # stable
    load = [collections.Counter() for _ in range(k)]
    folds = {}
    for d in docs:
        has = per_doc[d]
        f = min(range(k), key=lambda i: (load[i]["uncertain"] if has["uncertain"] else 0,
                                         load[i]["absent"] if has["absent"] else 0,
                                         sum(load[i].values()), i))
        folds[d] = f
        load[f] += per_doc[d]
    return folds


def fold_counts(examples: Sequence[dict], folds: Mapping[str, int]) -> list[dict]:
    k = max(folds.values()) + 1
    out = [{"fold": i, "documents": 0, "examples": 0, **{lab: 0 for lab in LABELS}}
           for i in range(k)]
    for f in folds.values():
        out[f]["documents"] += 1
    for x in examples:
        row = out[folds[x["doc_id"]]]
        row["examples"] += 1
        row[x["label"]] += 1
    return out


# ---------------------------------------------------------------- students

def truncate_layers(encoder, keep: Sequence[int]):
    """Keep only the listed transformer layers of a BERT-style encoder, in place.

    DistilBERT-style initialisation: a 6-layer student from a 12-layer model by
    keeping every other layer. Embeddings and the kept layers' weights are unchanged."""
    from torch import nn

    layers = encoder.encoder.layer
    if not keep or sorted(set(keep)) != list(keep) or keep[-1] >= len(layers) or keep[0] < 0:
        raise ValueError(f"keep must be increasing layer indices below {len(layers)}")
    encoder.encoder.layer = nn.ModuleList(layers[i] for i in keep)
    encoder.config.num_hidden_layers = len(keep)
    return encoder


def build_student(model_name: str, vocab_size: int, keep_layers: Sequence[int] | None = None):
    """A MarkerClassifier from a pretrained (not fine-tuned) encoder, optionally truncated."""
    from clinical_insights.context.model import MarkerClassifier

    model = MarkerClassifier.from_base(model_name, vocab_size)
    if keep_layers:
        truncate_layers(model.encoder, keep_layers)
    return model


# ---------------------------------------------------------------- training

def encode_examples(tokenizer, examples, max_length, teacher: Mapping[str, list] | None = None):
    from clinical_insights.context.inputs import encode

    out = []
    for x in examples:
        enc = encode(tokenizer, x["sentence"], x["start"], x["end"], max_length)
        enc["y"] = LABEL2ID[x["label"]]
        if teacher is not None:
            enc["t"] = teacher[x["id"]]
        out.append(enc)
    return out


def iterate(encoded, batch_size, pad_id, rng=None):
    """Padded batches: (input_ids, attention_mask, e_index, gold, teacher logits or None)."""
    import torch

    order = list(range(len(encoded)))
    if rng is not None:
        rng.shuffle(order)
    for k in range(0, len(order), batch_size):
        chunk = [encoded[i] for i in order[k:k + batch_size]]
        width = max(len(x["input_ids"]) for x in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for r, x in enumerate(chunk):
            ids[r, :len(x["input_ids"])] = torch.tensor(x["input_ids"])
            mask[r, :len(x["input_ids"])] = 1
        t = torch.tensor([x["t"] for x in chunk]) if "t" in chunk[0] else None
        yield (ids, mask, torch.tensor([x["e_index"] for x in chunk]),
               torch.tensor([x["y"] for x in chunk]), t)


def logits_for(model, tokenizer, examples, max_length, device, batch_size=64) -> list[list[float]]:
    """Raw logits (float32, no mixed precision) for each example, in order."""
    import torch

    model.eval()
    enc = encode_examples(tokenizer, examples, max_length)
    out = []
    with torch.inference_mode():
        for ids, mask, e_idx, _, _ in iterate(enc, batch_size, tokenizer.pad_token_id):
            out += model(ids.to(device), mask.to(device), e_idx.to(device)).float().cpu().tolist()
    return out


def fit(model, tokenizer, train_ex, dev_ex, *, epochs: int, lr: float = 3e-5,
        batch_size: int = 16, max_length: int = 192, seed: int = 0, device=None,
        teacher: Mapping[str, list] | None = None, temperature: float = 1.0,
        alpha: float = 0.0, select: str = "last", live=None) -> dict:
    """Train `model` in place; the optimisation recipe matches train.train_one (AdamW,
    weight decay 0.01 except biases/LayerNorm, 10% linear warm-up, clipping at 1.0,
    mixed precision on GPU).

    select="last" keeps the final epoch (fold teachers: no dev-based choice, like the
    published teacher, whose best epoch was its last); select="best_dev" keeps the
    epoch with the best dev macro-F1 (students; dev is the selection split). Dev
    macro-F1 is recorded every epoch either way. Returns the history, the kept
    epoch's dev report and predictions; the model ends holding the kept weights.
    """
    import copy

    import torch
    from torch import nn
    from transformers import get_linear_schedule_with_warmup

    from clinical_insights.context.metrics import report

    if select not in ("last", "best_dev"):
        raise ValueError("select must be 'last' or 'best_dev'")
    if alpha > 0 and teacher is None:
        raise ValueError("alpha > 0 needs teacher logits")
    device = device or next(model.parameters()).device
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_enc = encode_examples(tokenizer, train_ex, max_length, teacher if alpha > 0 else None)
    dev_enc = encode_examples(tokenizer, dev_ex, max_length)
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=lr)
    total = epochs * math.ceil(len(train_ex) / batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = random.Random(seed)
    dev_gold = [x["label"] for x in dev_ex]
    pad = tokenizer.pad_token_id

    history, kept, kept_state = [], None, None
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for ids, mask, e_idx, y, t in iterate(train_enc, batch_size, pad, rng):
            with torch.autocast(device.type, enabled=amp):
                logits = model(ids.to(device), mask.to(device), e_idx.to(device))
            loss = distill_loss(logits, None if t is None else t.to(device), y.to(device),
                                temperature=temperature, alpha=alpha)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(y)
        model.eval()
        preds = []
        with torch.inference_mode():
            for ids, mask, e_idx, _, _ in iterate(dev_enc, batch_size * 2, pad):
                with torch.autocast(device.type, enabled=amp):
                    out = model(ids.to(device), mask.to(device), e_idx.to(device))
                preds += [LABELS[i] for i in out.argmax(-1).tolist()]
        r = report(dev_gold, preds)
        history.append({"epoch": epoch, "train_loss": running / len(train_ex),
                        "dev_macro_f1": r["macro_f1"]})
        if live is not None:
            live.log({"epoch": epoch, "train_loss": history[-1]["train_loss"],
                      "dev/macro_f1": r["macro_f1"],
                      **{f"dev/{lab}_f1": v["f1"] for lab, v in r["per_label"].items()}},
                     step=epoch)
        if select == "last" or kept is None or r["macro_f1"] > kept["macro_f1"]:
            kept = {**r, "epoch": epoch, "preds": preds}
            if select == "best_dev" and epoch < epochs:
                kept_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            else:
                kept_state = None  # the live weights are the kept ones
    if kept_state is not None and kept["epoch"] != epochs:
        model.load_state_dict(kept_state)
    preds = kept.pop("preds")
    return {"history": history, "kept_epoch": kept.pop("epoch"), "dev": kept, "dev_preds": preds}


# ---------------------------------------------------------------- teacher-signal checks

def _softmax(logits: Sequence[float], t: float = 1.0) -> list[float]:
    z = [v / t for v in logits]
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _nll(rows, t):
    return sum(-math.log(max(_softmax(lg, t)[LABEL2ID[g]], 1e-300)) for g, lg in rows) / len(rows)


def _ece(rows, t, bins=10):
    groups = collections.defaultdict(list)
    for g, lg in rows:
        p = _softmax(lg, t)
        i = max(range(len(p)), key=p.__getitem__)
        groups[min(int(p[i] * bins), bins - 1)].append((p[i], LABELS[i] == g))
    return sum(len(v) / len(rows) * abs(statistics.fmean(c for c, _ in v)
                                        - statistics.fmean(a for _, a in v))
               for v in groups.values())


TEMPERATURE_GRID = [round(0.5 + 0.1 * i, 1) for i in range(46)]  # 0.5 .. 5.0


def _fit_temperature(rows) -> float:
    return min(TEMPERATURE_GRID, key=lambda t: _nll(rows, t))


def held_out_temperature(rows, doc_ids: Sequence[str], seed: int = 0) -> list[dict]:
    """Does the fitted temperature carry over to unseen documents?

    The documents are shuffled (seed 0) and cut in half; T is fitted on one half and
    NLL / ECE are measured on the other at T = 1 and at the fitted T, both ways round.
    Fitting T on all the rows and scoring the same rows is in-sample; this is not.
    """
    docs = sorted(set(doc_ids))
    random.Random(seed).shuffle(docs)
    first = set(docs[: len(docs) // 2])
    halves = {"A": [r for r, d in zip(rows, doc_ids, strict=True) if d in first],
              "B": [r for r, d in zip(rows, doc_ids, strict=True) if d not in first]}
    out = []
    for fit_on, score_on in (("A", "B"), ("B", "A")):
        t = _fit_temperature(halves[fit_on])
        held = halves[score_on]
        out.append({"fit_on": fit_on, "scored_on": score_on, "t": t,
                    "n_fit": len(halves[fit_on]), "n_scored": len(held),
                    "nll_at_1": _nll(held, 1.0), "nll_at_t": _nll(held, t),
                    "ece_10_bins_at_1": _ece(held, 1.0), "ece_10_bins_at_t": _ece(held, t)})
    return out


def signal_report(gold: Sequence[str], logits: Sequence[Sequence[float]],
                  fit_temperature: bool = True,
                  doc_ids: Sequence[str] | None = None) -> dict:
    """How much a teacher's outputs could teach, measured against gold labels.

    - calibration: accuracy vs confidence (ECE, NLL, confidence bands) and, for a
      held-out split, the temperature that minimises NLL (not meaningful on data the
      teacher was trained on, so optional)
    - dark knowledge: probability on the labels the teacher did not pick
      (1 - confidence), by gold label and by right / wrong, and as a student would
      see it after dividing the logits by T = 2 and 4
    - runner-up: when the teacher is wrong, how often its second choice is the gold label
    - with doc_ids (and fit_temperature): the temperature fitted on half the documents and
      scored on the other half (held_out_temperature)
    """
    rows = list(zip(gold, logits, strict=True))
    probs = [_softmax(lg) for _, lg in rows]
    pred = [LABELS[max(range(len(p)), key=p.__getitem__)] for p in probs]
    conf = [max(p) for p in probs]
    right = [p == g for p, g in zip(pred, gold, strict=True)]

    def other_mass(idx, t=1.0):
        return [1 - max(_softmax(rows[i][1], t)) for i in idx]

    def mass_summary(idx):
        if not idx:
            return None
        m = other_mass(idx)
        return {"n": len(idx), "median": statistics.median(m),
                "share_above_0.01": sum(v > 0.01 for v in m) / len(m),
                "share_below_1e-4": sum(v < 1e-4 for v in m) / len(m),
                "median_at_T2": statistics.median(other_mass(idx, 2.0)),
                "median_at_T4": statistics.median(other_mass(idx, 4.0))}

    everyone = range(len(rows))
    bands = []
    for lo, hi in ((0.0, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.01)):
        idx = [i for i in everyone if lo <= conf[i] < hi]
        bands.append({"band": f"{lo}-{min(hi, 1.0)}", "n": len(idx),
                      "mean_confidence": statistics.fmean(conf[i] for i in idx) if idx else None,
                      "accuracy": sum(right[i] for i in idx) / len(idx) if idx else None})
    wrong = [i for i in everyone if not right[i]]
    runner_up = [LABELS[sorted(range(len(LABELS)), key=lambda j: -probs[i][j])[1]] for i in wrong]
    out = {
        "n": len(rows), "accuracy": sum(right) / len(rows),
        "mean_confidence": statistics.fmean(conf),
        "nll": _nll(rows, 1.0), "ece_10_bins": _ece(rows, 1.0), "confidence_bands": bands,
        "other_label_mass": {
            "all": mass_summary(list(everyone)),
            "right": mass_summary([i for i in everyone if right[i]]),
            "wrong": mass_summary(wrong),
            **{f"gold_{lab}": mass_summary([i for i in everyone if gold[i] == lab])
               for lab in LABELS}},
        "errors": len(wrong),
        "errors_gold_is_runner_up": sum(r == gold[i] for r, i in zip(runner_up, wrong,
                                                                     strict=True)),
    }
    if fit_temperature:
        best = _fit_temperature(rows)
        out["calibration_temperature"] = {"t": best, "nll": _nll(rows, best),
                                          "ece_10_bins": _ece(rows, best), "grid": [0.5, 5.0]}
        if doc_ids is not None:
            split = held_out_temperature(rows, doc_ids)
            out["calibration_temperature"]["two_half_document_split"] = split
    return out


# ---------------------------------------------------------------- step 0 driver

def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def _read_logits(path: Path) -> dict[str, list[float]]:
    return {r["id"]: r["logits"] for r in map(json.loads, path.open(encoding="utf-8"))}


def teacher_signal(data: Path, out: Path, *, k: int = 5, seed: int = 0,
                   base_model: str | None = None, batch_size: int = 16, lr: float = 3e-5,
                   max_length: int = 192, max_epochs: int = 30, limit: int = 0) -> None:
    """Write OUT/teacher/: in-sample logits of the published teacher on train and dev,
    the fold assignment, and per fold: out-of-fold train logits, dev logits, metrics.
    Resumable: a fold whose metrics file exists is skipped."""
    import platform

    import torch
    import transformers
    from transformers import AutoTokenizer

    from clinical_insights.context import HUB_MODEL, HUB_REVISION
    from clinical_insights.context.inputs import E_END, E_START
    from clinical_insights.context.model import ContextClassifier
    from clinical_insights.context.train import DEFAULT_MODEL, epochs_for, load_split

    base_model = base_model or DEFAULT_MODEL
    tdir = out / "teacher"
    tdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train, dev = load_split(data, "train"), load_split(data, "dev")
    if limit:  # smoke tests only: an even spread, so every fold still gets documents
        train = train[::max(1, len(train) // limit)][:limit]
        dev = dev[::max(1, len(dev) // max(1, limit // 4))][:max(1, limit // 4)]
    env = {"torch": torch.__version__, "transformers": transformers.__version__,
           "python": platform.python_version(),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    print(json.dumps(env), flush=True)

    # In-sample: the published teacher on the data it was trained on (and on dev).
    if not (tdir / "insample_train.jsonl").exists():
        clf = ContextClassifier.load(HUB_MODEL, revision=HUB_REVISION, device=str(device))
        for name, xs in (("dev", dev), ("train", train)):
            lg = logits_for(clf.model, clf.tokenizer, xs, clf.max_length, device)
            _write_jsonl(tdir / f"insample_{name}.jsonl",
                         ({"id": x["id"], "logits": v} for x, v in zip(xs, lg, strict=True)))
        del clf
        print("in-sample logits written", flush=True)

    folds = document_folds(train, k, seed)
    (tdir / "folds.json").write_text(json.dumps(
        {"k": k, "seed": seed, "counts": fold_counts(train, folds), "doc_fold": folds},
        indent=1) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    for f in range(k):
        done = tdir / f"fold{f}.json"
        if done.exists():
            print(f"skip fold {f} (done)", flush=True)
            continue
        fit_ex = [x for x in train if folds[x["doc_id"]] != f]
        held = [x for x in train if folds[x["doc_id"]] == f]
        from clinical_insights.context.model import MarkerClassifier

        random.seed(seed)
        torch.manual_seed(seed)
        model = MarkerClassifier.from_base(base_model, len(tokenizer)).to(device)
        epochs = epochs_for(len(fit_ex), batch_size, max_epochs)  # the published recipe
        t0 = time.time()
        res = fit(model, tokenizer, fit_ex, dev, epochs=epochs, lr=lr, batch_size=batch_size,
                  max_length=max_length, seed=seed, device=device, select="last")
        for name, xs in (("oof", held), ("dev", dev)):
            lg = logits_for(model, tokenizer, xs, max_length, device)
            _write_jsonl(tdir / f"fold{f}_{name}.jsonl",
                         ({"id": x["id"], "logits": v} for x, v in zip(xs, lg, strict=True)))
        res.pop("dev_preds")
        done.write_text(json.dumps({
            "fold": f, "n_fit": len(fit_ex), "n_held_out": len(held), "epochs": epochs,
            "base_model": base_model, "seed": seed, "lr": lr, "batch_size": batch_size,
            "max_length": max_length, **res, "seconds": round(time.time() - t0, 1), "env": env},
            indent=1) + "\n")  # last: marks the fold done
        print(f"fold {f}: fit {len(fit_ex)}, held out {len(held)}, dev macro-F1 "
              f"{res['dev']['macro_f1']:.3f} ({round(time.time() - t0)}s)", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def report_signal(teacher_dir: Path, data: Path, out_file: Path) -> dict:
    """Diagnostics of the step-0 logits (no model needed) -> out_file."""
    rows = [json.loads(line) for line in (data / "maccrobat_context.jsonl").open(encoding="utf-8")]
    keep = [x for x in rows if x["in_scope"] and x["split"] in ("train", "dev")]
    gold = {x["id"]: x["label"] for x in keep}
    doc = {x["id"]: x["doc_id"] for x in keep}
    info = json.loads((teacher_dir / "folds.json").read_text())
    k = info["k"]

    def rep(logits: Mapping[str, list], held_out: bool):
        ids = sorted(logits)
        return signal_report([gold[i] for i in ids], [logits[i] for i in ids],
                             fit_temperature=held_out,
                             doc_ids=[doc[i] for i in ids] if held_out else None)

    oof: dict[str, list] = {}
    for f in range(k):
        oof |= _read_logits(teacher_dir / f"fold{f}_oof.jsonl")
    insample = _read_logits(teacher_dir / "insample_train.jsonl")
    if set(oof) != set(insample):
        raise ValueError("out-of-fold and in-sample logits cover different examples")
    folds = [json.loads((teacher_dir / f"fold{f}.json").read_text()) for f in range(k)]
    result = {
        "train_insample": rep(insample, held_out=False),
        "train_out_of_fold": rep(oof, held_out=True),
        "dev_published_teacher": rep(_read_logits(teacher_dir / "insample_dev.jsonl"), True),
        "fold_teachers": [{"fold": r["fold"], "n_fit": r["n_fit"], "n_held_out": r["n_held_out"],
                           "epochs": r["epochs"], "dev_macro_f1": r["dev"]["macro_f1"],
                           "seconds": r["seconds"]} for r in folds],
        "fold_counts": info["counts"],
        "agreement_insample_vs_oof_argmax": sum(
            max(range(len(LABELS)), key=insample[i].__getitem__)
            == max(range(len(LABELS)), key=oof[i].__getitem__) for i in insample) / len(insample),
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=1) + "\n")
    return result


# ---------------------------------------------------------------- student runs

ARMS = ("gold", "insample", "oof")  # gold = fine-tuning on gold labels only (alpha 0)
TEACHER_FILES = {"insample": "teacher_insample_train.jsonl", "oof": "teacher_oof_train.jsonl"}


def merged_teacher(teacher_dir: Path, signal: str) -> dict[str, list[float]]:
    """Train-split teacher logits from the step-0 folder: 'insample' or 'oof'."""
    if signal == "insample":
        return _read_logits(teacher_dir / "insample_train.jsonl")
    if signal == "oof":
        k = json.loads((teacher_dir / "folds.json").read_text())["k"]
        out: dict[str, list[float]] = {}
        for f in range(k):
            part = _read_logits(teacher_dir / f"fold{f}_oof.jsonl")
            if set(part) & set(out):
                raise ValueError(f"fold {f} repeats examples of an earlier fold")
            out |= part
        return out
    raise ValueError(f"unknown teacher signal {signal!r}")


def write_teacher_files(teacher_dir: Path, out_dir: Path) -> list[Path]:
    """One flat file per signal (Kaggle datasets are flat): id + logits per line."""
    paths = []
    for signal, name in TEACHER_FILES.items():
        logits = merged_teacher(teacher_dir, signal)
        _write_jsonl(out_dir / name, ({"id": i, "logits": v} for i, v in sorted(logits.items())))
        paths.append(out_dir / name)
    return paths


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def train_students(data: Path, out: Path, *, student: str, keep_layers: Sequence[int] | None,
                   arms: Sequence[str], seeds: Sequence[int], teacher_dir: Path,
                   temperature: float, alpha: float, epochs: int, tag: str, lr: float = 3e-5,
                   batch_size: int = 16, max_length: int = 192, wandb_project: str | None = None,
                   wandb_entity: str | None = None, make_model=None, make_tokenizer=None,
                   device=None, save_model: bool = False) -> list[dict]:
    """Train one student per (arm, seed); select the best dev epoch.

    Writes OUT/distill/<tag>/<arm>_seed<seed>.json (+ predictions/<arm>_seed<seed>.jsonl,
    dev predictions). Finished runs are skipped, so a rerun resumes. teacher_dir holds
    the flat teacher files (write_teacher_files). make_model(vocab_size) and
    make_tokenizer() exist so tests can pass a tiny model. save_model also writes the
    kept weights to OUT/distill/<tag>/model/<arm>_seed<seed>/ in the model.py layout
    (loadable with ContextClassifier), without the unused pooler.
    """
    import os
    import platform

    import torch
    import transformers

    from clinical_insights.context.inputs import E_END, E_START
    from clinical_insights.context.train import load_split

    if unknown := set(arms) - set(ARMS):
        raise ValueError(f"unknown arms {sorted(unknown)}; choose from {ARMS}")
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if make_tokenizer is None:
        def make_tokenizer():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(student)
            tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
            return tok
    if make_model is None:
        def make_model(vocab_size):
            return build_student(student, vocab_size, keep_layers)

    train, dev = load_split(data, "train"), load_split(data, "dev")
    tokenizer = make_tokenizer()
    teachers = {}
    for arm in arms:
        if arm != "gold":
            teachers[arm] = _read_logits(teacher_dir / TEACHER_FILES[arm])
            if missing := {x["id"] for x in train} - set(teachers[arm]):
                raise ValueError(f"{arm} teacher has no logits for {len(missing)} training "
                                 "examples")
    env = {"torch": torch.__version__, "transformers": transformers.__version__,
           "python": platform.python_version(),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    rdir = out / "distill" / tag
    results = []
    for arm in arms:
        for seed in seeds:
            name = f"{arm}_seed{seed}"
            res_path = rdir / f"{name}.json"
            if res_path.exists():
                print(f"skip {tag}/{name} (done)", flush=True)
                results.append(json.loads(res_path.read_text()))
                continue
            arm_alpha = 0.0 if arm == "gold" else alpha
            config = {"student": student, "keep_layers": list(keep_layers or []), "arm": arm,
                      "seed": seed, "temperature": temperature, "alpha": arm_alpha,
                      "epochs": epochs, "lr": lr, "batch_size": batch_size,
                      "max_length": max_length, "select": "best_dev", "tag": tag}
            random.seed(seed)
            torch.manual_seed(seed)
            model = make_model(len(tokenizer)).to(device)
            live = None
            if wandb_project:
                import wandb
                live = wandb.init(project=wandb_project, entity=wandb_entity,
                                  # "B/T2_a0.5" -> group distill-B: one W&B group per
                                  # experiment, one run per (setting, arm, seed)
                                  name=f"{tag}/{name}", group=f"distill-{tag.split('/')[0]}",
                                  job_type="distill", tags=["distill", tag, arm],
                                  config={**config, "params": n_params(model), "env": env,
                                          "git_commit": os.environ.get("GIT_COMMIT")},
                                  reinit="finish_previous")
            t0 = time.time()
            res = fit(model, tokenizer, train, dev, epochs=epochs, lr=lr, batch_size=batch_size,
                      max_length=max_length, seed=seed, device=device,
                      teacher=teachers.get(arm), temperature=temperature, alpha=arm_alpha,
                      select="best_dev", live=live)
            preds = res.pop("dev_preds")
            params = n_params(model)  # counted as in A-C, pooler included
            if save_model:
                from clinical_insights.context.model import save_classifier
                # The pooler (a sentence-level layer) is never read by the classifier:
                # dropping it saves 0.6M parameters; ContextClassifier.load handles both.
                if getattr(model.encoder, "pooler", None) is not None:
                    model.encoder.pooler = None
                save_classifier(model, tokenizer, rdir / "model" / name, base_model=student,
                                max_length=max_length,
                                extra={"distillation": config, "dev_macro_f1":
                                       res["dev"]["macro_f1"], "kept_epoch": res["kept_epoch"]})
            result = {**config, "params": params, "n_train": len(train), **res,
                      "seconds": round(time.time() - t0, 1), "env": env}
            if live is not None:
                from clinical_insights.tracking_wandb import wandb_summary
                live.summary.update(wandb_summary(res["dev"], "dev") | {
                    "kept_epoch": res["kept_epoch"], "params": result["params"]})
                result["wandb"] = {"run_id": live.id, "url": live.url}
                live.finish()
            _write_jsonl(rdir / "predictions" / f"{name}.jsonl",
                         ({"id": x["id"], "pred": p} for x, p in zip(dev, preds, strict=True)))
            res_path.write_text(json.dumps(result, indent=1) + "\n")  # last: marks run done
            per = res["dev"]["per_label"]
            print(f"{tag}/{name}: dev macro-F1 {res['dev']['macro_f1']:.3f} (uncertain F1 "
                  f"{per['uncertain']['f1']:.3f}; epoch {res['kept_epoch']}/{epochs}, "
                  f"{result['seconds']}s)", flush=True)
            results.append(result)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def main(argv=None) -> None:
    from clinical_insights.paths import PROCESSED_DIR, REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ts = sub.add_parser("teacher-signal", help="step 0 on a GPU: in-sample and out-of-fold logits")
    ts.add_argument("--data", type=Path, required=True)
    ts.add_argument("--out", type=Path, required=True)
    ts.add_argument("--folds", type=int, default=5)
    ts.add_argument("--limit", type=int, default=0, help="smoke tests only")
    rs = sub.add_parser("report-signal", help="diagnostics of the step-0 logits (CPU, seconds)")
    rs.add_argument("--teacher-dir", type=Path, default=REPO_ROOT / "results/distill/teacher")
    rs.add_argument("--data", type=Path, default=PROCESSED_DIR)
    rs.add_argument("--out", type=Path, default=REPO_ROOT / "results/distill/teacher_signal.json")
    st = sub.add_parser("train-student", help="students per (arm, seed), best dev epoch")
    st.add_argument("--data", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    st.add_argument("--teacher-dir", type=Path, required=True,
                    help="folder with teacher_{insample,oof}_train.jsonl")
    st.add_argument("--student", required=True, help="pretrained encoder (Hub id)")
    st.add_argument("--keep-layers", help="e.g. 0,2,4,6,8,10 to truncate the encoder")
    st.add_argument("--arms", default="gold,insample,oof")
    st.add_argument("--seeds", default="0,1,2")
    st.add_argument("--temperature", type=float, default=2.0)
    st.add_argument("--alpha", type=float, default=0.5)
    st.add_argument("--epochs", type=int, default=6)
    st.add_argument("--lr", type=float, default=3e-5)
    st.add_argument("--tag", required=True, help="results go to OUT/distill/<tag>/")
    st.add_argument("--wandb-project")
    st.add_argument("--wandb-entity")
    st.add_argument("--save-model", action="store_true",
                    help="also save the kept weights (model/<arm>_seed<s>/)")
    args = ap.parse_args(argv)
    if args.cmd == "teacher-signal":
        teacher_signal(args.data, args.out, k=args.folds, limit=args.limit)
    elif args.cmd == "train-student":
        keep = [int(i) for i in args.keep_layers.split(",")] if args.keep_layers else None
        train_students(args.data, args.out, student=args.student, keep_layers=keep,
                       arms=args.arms.split(","), seeds=[int(s) for s in args.seeds.split(",")],
                       teacher_dir=args.teacher_dir, temperature=args.temperature,
                       alpha=args.alpha, epochs=args.epochs, lr=args.lr, tag=args.tag,
                       wandb_project=args.wandb_project, wandb_entity=args.wandb_entity,
                       save_model=args.save_model)
    else:
        r = report_signal(args.teacher_dir, args.data, args.out)
        for name in ("train_insample", "train_out_of_fold", "dev_published_teacher"):
            s = r[name]
            m = s["other_label_mass"]
            print(f"{name:22} acc {s['accuracy']:.4f}  median other-label mass "
                  f"{m['all']['median']:.2e} (gold uncertain {m['gold_uncertain']['median']:.2e})"
                  f"  errors {s['errors']}, gold runner-up {s['errors_gold_is_runner_up']}")
        print("fold teachers dev macro-F1:",
              [round(f["dev_macro_f1"], 3) for f in r["fold_teachers"]])


if __name__ == "__main__":
    main()
