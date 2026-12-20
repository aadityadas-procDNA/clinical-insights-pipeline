"""MACCROBAT2020 -> context-detection examples.

    uv run python -m clinical_insights.data.maccrobat

One example per event: the sentence it sits in, the entity's character span
inside that sentence, and its context label. Only events can carry a
POLARITY attribute, so non-event spans (Age, Biological_structure, ...) are
not examples: they would be "present" by construction and teach nothing.

Writes
  data/splits/maccrobat.json             document ids per split (committed)
  data/processed/maccrobat_context.jsonl one example per line (rebuilt, not committed)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from clinical_insights.context import LABELS
from clinical_insights.data.brat import parse_ann, parse_attributes, parse_events
from clinical_insights.paths import DATA_DIR, PROCESSED_DIR, RAW_DIR

ZIP = RAW_DIR / "maccrobat" / "MACCROBAT2020.zip"
SPLIT_FILE = DATA_DIR / "splits" / "maccrobat.json"
SCOPE_FILE = DATA_DIR / "splits" / "maccrobat_scope.json"
OUT = PROCESSED_DIR / "maccrobat_context.jsonl"

DISCONTINUOUS_TRIGGER = "discontinuous_trigger"

# POLARITY value -> context label. MAYBE_NEG ("probably not") goes to
# uncertain, not absent: the writer did not commit to absence.
_POLARITY_TO_LABEL = {
    None: "present",
    "POS": "present",
    "NEG": "absent",
    "UNCERTAIN": "uncertain",
    "MAYBE_POS": "uncertain",
    "MAYBE_NEG": "uncertain",
}


def context_label(polarity: str | None) -> str:
    try:
        return _POLARITY_TO_LABEL[polarity]
    except KeyError:
        raise ValueError(f"unknown POLARITY value: {polarity!r}") from None


def read_documents(zip_path: Path = ZIP) -> Iterator[tuple[str, str, str]]:
    """Yield (doc_id, text, ann) for each .txt/.ann pair, sorted by id."""
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for ann_name in sorted(n for n in names if n.endswith(".ann")):
            txt_name = ann_name[:-4] + ".txt"
            if txt_name not in names:
                raise ValueError(f"{ann_name} has no matching .txt")
            yield (Path(ann_name).stem, z.read(txt_name).decode("utf-8"),
                   z.read(ann_name).decode("utf-8"))


def build_examples(doc_id: str, text: str, ann: str) -> tuple[list[dict], list[tuple[str, str]]]:
    """Examples for one document, plus (example id, reason) for each dropped event."""
    spans = {s.id: s for s in parse_ann(ann)[0]}
    polarity: dict[str, str] = {}
    for a in parse_attributes(ann):
        if a.name != "POLARITY":
            continue  # TREND (INC/DEC/STAY) is not context
        if a.target in polarity:
            raise ValueError(f"{doc_id}: two POLARITY values on {a.target}")
        polarity[a.target] = a.value

    examples, dropped = [], []
    for ev in parse_events(ann):
        xid = f"{doc_id}-{ev.id}"
        span = spans.get(ev.trigger)
        if span is None:  # parse_ann dropped it: discontinuous
            dropped.append((xid, DISCONTINUOUS_TRIGGER))
            continue
        # MACCROBAT: one sentence per line. No trigger crosses a line break
        # (checked), so the sentence is the line around the span.
        line_start = text.rfind("\n", 0, span.start) + 1
        line_end = text.find("\n", span.end)
        line_end = len(text) if line_end == -1 else line_end
        if "\n" in text[span.start:span.end]:
            raise ValueError(f"{xid}: trigger crosses a line break")
        pol = polarity.get(ev.id)
        examples.append({
            "id": xid,
            "doc_id": doc_id,
            "event_id": ev.id,
            "entity_type": ev.type,
            "sentence": text[line_start:line_end],
            "start": span.start - line_start,
            "end": span.end - line_start,
            "entity": text[span.start:span.end],
            "polarity": pol,  # raw value kept so the mapping stays reversible
            "label": context_label(pol),
        })
    return examples, dropped


def out_of_scope_types(examples: Iterable[dict]) -> list[str]:
    """Entity types never absent or uncertain in the TRAIN split.

    Decided on train only: looking at dev/test to choose the task's scope would
    let the test set shape the experiment.
    """
    examples = list(examples)
    seen = {x["entity_type"] for x in examples}
    contextual = {x["entity_type"] for x in examples
                  if x["split"] == "train" and x["label"] != "present"}
    return sorted(seen - contextual)


def split_documents(doc_ids: Iterable[str], seed: int = 42,
                    sizes: tuple[int, int, int] = (140, 30, 30)) -> dict[str, list[str]]:
    """Random document-level split. Sorting first makes it independent of input order."""
    ids = sorted(doc_ids)
    if len(ids) != sum(sizes):
        raise ValueError(f"{len(ids)} documents but split sizes sum to {sum(sizes)}")
    random.Random(seed).shuffle(ids)
    n_train, n_dev, _ = sizes
    return {"train": sorted(ids[:n_train]),
            "dev": sorted(ids[n_train:n_train + n_dev]),
            "test": sorted(ids[n_train + n_dev:])}


def main(seed: int) -> None:
    docs = list(read_documents())
    examples, dropped = [], []
    for doc_id, text, ann in docs:
        n_events = sum(1 for line in ann.splitlines() if line.startswith("E"))
        xs, ds = build_examples(doc_id, text, ann)
        if len(xs) + len(ds) != n_events:
            raise AssertionError(f"{doc_id}: {len(xs)} + {len(ds)} != {n_events} events")
        examples += xs
        dropped += ds

    # The split file is committed: a list of ids survives library and Python
    # version changes that could alter what a seed produces.
    if SPLIT_FILE.exists():
        splits = json.loads(SPLIT_FILE.read_text())
    else:
        splits = {"seed": seed, **split_documents((d for d, _, _ in docs), seed)}
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(splits, indent=1) + "\n")
    split_of = {d: s for s in ("train", "dev", "test") for d in splits[s]}
    examples = [{**x, "split": split_of[x["doc_id"]]} for x in examples]

    excluded = out_of_scope_types(examples)
    SCOPE_FILE.write_text(json.dumps({
        "rule": "event types never absent or uncertain in the TRAIN split are out of scope",
        "out_of_scope_types": excluded}, indent=1) + "\n")
    examples = [{**x, "in_scope": x["entity_type"] not in excluded} for x in examples]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for x in examples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print(f"{len(docs)} documents, {len(examples)} examples, dropped {len(dropped)} "
          f"({dict(collections.Counter(r for _, r in dropped))})")
    print(f"out of scope (decided on train): {excluded}")
    for name, keep in (("all", lambda x: True), ("in scope", lambda x: x["in_scope"])):
        table = collections.Counter((x["split"], x["label"]) for x in examples if keep(x))
        print(f" {name}:")
        for s in ("train", "dev", "test"):
            print(f"  {s:5}", {lab: table[(s, lab)] for lab in LABELS})
    print(f"wrote {len(examples)} examples to {OUT.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=42,
                    help="only used when data/splits/maccrobat.json does not exist yet")
    main(ap.parse_args().seed)
