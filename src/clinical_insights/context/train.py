"""Fine-tune an entity-marker classifier; run the learning curve.

    python -m clinical_insights.context.train --data DIR --out DIR
        [--model NAME] [--sizes 50,100,...,all] [--seeds 0,1,2]

DIR must contain maccrobat_context.jsonl. For each (training-set size, seed)
the script trains on a random sample of in-scope TRAIN examples, picks the
epoch with the best dev macro-F1, and writes
    OUT/curve/n<size>_seed<seed>.json        metrics, config, timing
    OUT/predictions/n<size>_seed<seed>.jsonl dev predictions (id, pred)
Finished runs are skipped on a rerun, so an interrupted session resumes at
the next run. The test split is never read here.

Model: encoder -> hidden state at the [E] marker -> dropout -> linear (3 labels).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import random
import time
from pathlib import Path

import torch
import transformers
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from clinical_insights.context import LABELS
from clinical_insights.context.inputs import E_END, E_START, encode, learning_curve_subset
from clinical_insights.context.metrics import report

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


def load_split(data_dir: Path, split: str) -> list[dict]:
    if split == "test":
        raise ValueError("training code never reads the test split")
    with (data_dir / "maccrobat_context.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [x for x in rows if x["split"] == split and x["in_scope"]]


class MarkerClassifier(nn.Module):
    def __init__(self, model_name: str, vocab_size: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.resize_token_embeddings(vocab_size)  # room for [E], [/E]
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, len(LABELS))

    def forward(self, input_ids, attention_mask, e_index):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        marker = hidden[torch.arange(hidden.size(0), device=hidden.device), e_index]
        return self.head(self.dropout(marker))


def encode_all(tokenizer, examples, max_length):
    out = []
    for x in examples:
        enc = encode(tokenizer, x["sentence"], x["start"], x["end"], max_length)
        out.append({**enc, "y": LABEL2ID[x["label"]]})
    return out


def batches(encoded, batch_size, pad_id, rng=None):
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
        yield (ids, mask, torch.tensor([x["e_index"] for x in chunk]),
               torch.tensor([x["y"] for x in chunk]))


def epochs_for(n: int, batch_size: int, max_epochs: int, min_steps: int = 400) -> int:
    """Small training sets need more passes to get a comparable number of
    updates: at least `min_steps` optimizer steps, 4 to max_epochs epochs."""
    steps_per_epoch = math.ceil(n / batch_size)
    return min(max_epochs, max(4, math.ceil(min_steps / steps_per_epoch)))


@torch.no_grad()
def predict(model, encoded, batch_size, pad_id, device) -> list[str]:
    model.eval()
    preds = []
    for ids, mask, e_idx, _ in batches(encoded, batch_size * 2, pad_id):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(ids.to(device), mask.to(device), e_idx.to(device))
        preds += [LABELS[i] for i in logits.argmax(-1).tolist()]
    return preds


def train_one(train_ex, dev_ex, dev_enc, tokenizer, args, seed, device):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_enc = encode_all(tokenizer, train_ex, args.max_length)
    model = MarkerClassifier(args.model, len(tokenizer)).to(device)
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    epochs = epochs_for(len(train_ex), args.batch_size, args.max_epochs)
    total = epochs * math.ceil(len(train_ex) / args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    rng = random.Random(seed)
    dev_gold = [x["label"] for x in dev_ex]

    best = {"macro_f1": -1.0}
    best_state, history, stale = None, [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for ids, mask, e_idx, y in batches(train_enc, args.batch_size, tokenizer.pad_token_id, rng):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(ids.to(device), mask.to(device), e_idx.to(device)),
                               y.to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(y)
        preds = predict(model, dev_enc, args.batch_size, tokenizer.pad_token_id, device)
        r = report(dev_gold, preds)
        history.append({"epoch": epoch, "train_loss": running / len(train_ex),
                        "dev_macro_f1": r["macro_f1"]})
        if r["macro_f1"] > best["macro_f1"]:
            best = {**r, "epoch": epoch, "preds": preds}
            if args.save_model:
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best, history, epochs, best_state


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sizes", default="50,100,200,500,1000,2000,all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--limit-dev", type=int, default=0, help="smoke tests only")
    ap.add_argument("--save-model", action="store_true",
                    help="save weights of the full-data run with the first seed")
    args = ap.parse_args(argv)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_all = load_split(args.data, "train")
    dev_ex = load_split(args.data, "dev")
    if args.limit_dev:
        dev_ex = dev_ex[:args.limit_dev]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    dev_enc = encode_all(tokenizer, dev_ex, args.max_length)
    env = {"torch": torch.__version__, "transformers": transformers.__version__,
           "python": platform.python_version(),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    print(json.dumps(env), flush=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    sizes = [len(train_all) if s == "all" else int(s) for s in args.sizes.split(",")]
    for n in sizes:
        for seed in seeds:
            tag = f"n{n}_seed{seed}"
            res_path = args.out / "curve" / f"{tag}.json"
            if res_path.exists():
                print(f"skip {tag} (done)", flush=True)
                continue
            subset = learning_curve_subset(train_all, n, seed)
            t0 = time.time()
            best, history, epochs, state = train_one(subset, dev_ex, dev_enc, tokenizer, args,
                                                     seed, device)
            preds = best.pop("preds")
            result = {
                "n_train": len(subset), "seed": seed, "model": args.model,
                "train_label_counts": {lab: sum(x["label"] == lab for x in subset)
                                       for lab in LABELS},
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in ("data", "out")},
                "epochs_planned": epochs, "best_epoch": best.pop("epoch"),
                "dev": best, "history": history, "seconds": round(time.time() - t0, 1),
                "env": env,
            }
            res_path.parent.mkdir(parents=True, exist_ok=True)
            pred_path = args.out / "predictions" / f"{tag}.jsonl"
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            with pred_path.open("w", encoding="utf-8") as f:
                for x, p in zip(dev_ex, preds, strict=True):
                    f.write(json.dumps({"id": x["id"], "pred": p}) + "\n")
            res_path.write_text(json.dumps(result, indent=1) + "\n")  # last: marks run done
            print(f"{tag}: dev macro-F1 {best['macro_f1']:.3f} (epoch {result['best_epoch']}/"
                  f"{epochs}, {result['seconds']}s)", flush=True)
            if state is not None and n == len(train_all) and seed == seeds[0]:
                model_dir = args.out / "model"
                model_dir.mkdir(parents=True, exist_ok=True)
                torch.save(state, model_dir / "marker_classifier.pt")
                tokenizer.save_pretrained(model_dir)
                (model_dir / "config.json").write_text(json.dumps(
                    {"base_model": args.model, "labels": list(LABELS),
                     "max_length": args.max_length, "dev_macro_f1": best["macro_f1"]}, indent=1))


if __name__ == "__main__":
    main()
