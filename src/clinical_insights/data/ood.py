"""Out-of-domain evaluation sets for context detection (phase 4).

    uv run python -m clinical_insights.data.download     # fetches both sources
    uv run python -m clinical_insights.data.ood          # builds the two datasets

NegEx (clinical, gold concepts): the NegEx evaluation set (Chapman et al.),
de-identified discharge-summary sentences, each with a concept and a gold
negation status. Negated -> absent, Affirmed -> present, Possible -> uncertain
(no row uses Possible). The source has no licence: the text is used for
evaluation only and never committed; only aggregate scores are published.

BioScope abstracts (scientific, SILVER labels): biological abstracts with gold
negation / speculation cues and scopes but no entities (CC BY 2.0). Entities
come from scispaCy's en_core_sci_sm NER on a seeded sample of abstracts, and
each entity is labelled from the gold scopes:
    inside a speculation scope -> uncertain  (incl. hedged negation, as MAYBE_NEG
                                              is uncertain in MACCROBAT)
    inside a negation scope    -> absent
    otherwise                  -> present
Entities overlapping a cue, or crossing a scope edge, are dropped. BioScope
scopes cover everything syntactically negated, which is broader than
MACCROBAT's entity polarity, so these labels are noisy (audited by hand in
results/ood/bioscope_silver_audit.csv).

The clinical part of BioScope is masked in the public release (words replaced
by "*"); restoring it needs a separate corpus, so it is not used.

Writes data/processed/ood_negex.jsonl and data/processed/ood_bioscope.jsonl
(not committed) and results/ood/datasets.json (counts only).
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import random
import re
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from clinical_insights.paths import PROCESSED_DIR, RAW_DIR, REPO_ROOT

NEGEX_LABEL = {"negated": "absent", "affirmed": "present", "possible": "uncertain"}
BIOSCOPE_DOCS = 400  # seeded sample of abstracts (of 1,273); keeps CPU inference short
SEED = 0
SCISPACY_FIX = {  # the 0.5.4 config stores booleans as strings; spaCy 3.8 rejects that
    "vars.include_static_vectors": False,
    "components.tok2vec.model.embed.include_static_vectors": False,
    "components.tagger.model.normalize": False,
}


# ---------- NegEx ----------

def negex_examples(rows: list[list[str]]) -> tuple[list[dict], dict[str, int]]:
    out, dropped = [], collections.Counter()
    for r in rows[1:]:
        if len(r) < 4 or not r[1].strip():
            dropped["malformed_row"] += 1
            continue
        concept, sentence = r[1].strip(), r[2]
        hits = [m.start() for m in re.finditer(re.escape(concept), sentence, flags=re.I)]
        if not hits:
            dropped["concept_not_in_sentence"] += 1
            continue
        start = hits[0]
        out.append({"id": f"negex-{r[0]}", "doc_id": f"negex-{r[0]}", "sentence": sentence,
                    "start": start, "end": start + len(concept),
                    "entity": sentence[start:start + len(concept)], "entity_type": "Unknown",
                    "label": NEGEX_LABEL[r[3].strip().lower()],
                    "temporality": r[4].strip() if len(r) > 4 else None,
                    "experiencer": r[5].strip() if len(r) > 5 else None,
                    "multiple_matches": len(hits) > 1})
    return out, dict(dropped)


def build_negex(raw: Path) -> tuple[list[dict], dict]:
    with (raw / "negex" / "rsAnnotations-1-120-random.txt").open(
            encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    return negex_examples(rows)


# ---------- BioScope ----------

def flatten_sentence(el: ET.Element) -> dict:
    """Plain text of a <sentence>, with character offsets of every scope and cue."""
    parts: list[str] = []
    scopes: dict[str, tuple[int, int]] = {}
    cues: list[tuple[int, int, str, str]] = []

    def length() -> int:
        return sum(map(len, parts))

    def walk(node: ET.Element) -> None:
        start = length()
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)
        if node.tag == "xcope":
            scopes[node.get("id")] = (start, length())
        elif node.tag == "cue":
            cues.append((start, length(), node.get("type"), node.get("ref")))

    walk(el)
    raw = "".join(parts)
    shift = len(raw) - len(raw.lstrip())
    text = raw.strip()
    cue_type = {ref: t for _, _, t, ref in cues}
    return {"id": el.get("id"), "text": text,
            "scopes": [(a - shift, b - shift, cue_type.get(sid, "unknown"))
                       for sid, (a, b) in scopes.items()],
            "cues": [(a - shift, b - shift, t) for a, b, t, _ in cues]}


def silver_label(sent: dict, start: int, end: int) -> str | None:
    """Label from gold scopes, or None if the entity overlaps a cue or crosses a scope edge."""
    if any(a < end and start < b for a, b, _ in sent["cues"]):
        return None
    inside = set()
    for a, b, t in sent["scopes"]:
        if a <= start and end <= b:
            inside.add(t)
        elif a < end and start < b:
            return None
    if "speculation" in inside:
        return "uncertain"
    return "absent" if "negation" in inside else "present"


def load_scispacy(raw: Path):
    import spacy

    model_dir = raw / "models" / "extracted"
    if not model_dir.exists():
        src = raw / "models" / "en_core_sci_sm-0.5.4.tar.gz"
        with tarfile.open(src) as t:
            t.extractall(model_dir, filter="data")  # refuses links and paths outside model_dir
    cfg = glob.glob(str(model_dir / "**" / "config.cfg"), recursive=True)[0]
    return spacy.load(Path(cfg).parent, exclude=["parser", "lemmatizer"], config=SCISPACY_FIX)


def build_bioscope(raw: Path) -> tuple[list[dict], dict]:
    with zipfile.ZipFile(raw / "bioscope" / "bioscope.zip") as z:
        root = ET.fromstring(z.read("abstracts.xml"))
    docs = []
    for d in root.iter("Document"):
        pmid = d.findtext("DocID").strip()
        docs.append((pmid, [flatten_sentence(s) for s in d.iter("sentence")]))
    total_docs = len(docs)
    rng = random.Random(SEED)
    docs = sorted(rng.sample(sorted(docs, key=lambda x: x[0]), BIOSCOPE_DOCS),
                  key=lambda x: x[0])
    nlp = load_scispacy(raw)
    out, dropped = [], collections.Counter()
    for pmid, sentences in docs:
        for sent in sentences:
            for ent in nlp(sent["text"]).ents:
                lab = silver_label(sent, ent.start_char, ent.end_char)
                if lab is None:
                    dropped["overlaps_cue_or_crosses_scope"] += 1
                    continue
                out.append({"id": f"bioscope-{pmid}-{sent['id']}-{ent.start_char}",
                            "doc_id": f"bioscope-{pmid}", "sentence": sent["text"],
                            "start": ent.start_char, "end": ent.end_char, "entity": ent.text,
                            "entity_type": "Unknown", "label": lab})
    stats = {"abstracts_total": total_docs, "abstracts_sampled": len(docs),
             "sentences_sampled": sum(len(s) for _, s in docs), "dropped": dict(dropped)}
    return out, stats


def main() -> dict:
    raw = RAW_DIR
    summary = {}
    for name, build in (("negex", build_negex), ("bioscope", build_bioscope)):
        examples, info = build(raw)
        path = PROCESSED_DIR / f"ood_{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for x in examples:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        summary[name] = {"examples": len(examples),
                         "documents": len({x["doc_id"] for x in examples}),
                         "labels": dict(collections.Counter(x["label"] for x in examples)),
                         "info": info}
        print(name, json.dumps(summary[name]))
    out = REPO_ROOT / "results" / "ood" / "datasets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    main()
