"""Rule baselines for context detection.

MajorityBaseline  always "present": the floor every method must beat.
ConTextBaseline   medspaCy's ConText with its default rule set (102 rules).

ConText in one paragraph: a list of trigger phrases ("no", "possible",
"history of", ...), each with a category and a direction (forward, backward
or both). A trigger's scope runs from the trigger in its direction until a
terminator ("but", "however", ...) or the sentence end; every target entity
in the scope gets the trigger's category.
"""
from __future__ import annotations

from collections.abc import Sequence

import medspacy

# ConText category -> our label. Negation wins over uncertainty if both fire
# (e.g. "no definite pneumonia" is still asserted absent by the writer).
# HISTORICAL and FAMILY are not polarity: a historical problem was present.


class MajorityBaseline:
    name = "majority"

    def predict(self, examples: Sequence[dict]) -> list[str]:
        return ["present"] * len(examples)


class ConTextBaseline:
    def __init__(self, hypothetical_as: str = "uncertain"):
        if hypothetical_as not in ("uncertain", "present"):
            raise ValueError(hypothetical_as)
        self.hypothetical_as = hypothetical_as
        self.name = f"context_default(hypothetical={hypothetical_as})"
        # We pass gold entity spans, so no sentence splitter or target matcher.
        self.nlp = medspacy.load(medspacy_disable=["medspacy_pyrush", "medspacy_target_matcher"])
        self.context = self.nlp.get_pipe("medspacy_context")

    def _label(self, span) -> str:
        if span._.is_negated:
            return "absent"
        if span._.is_uncertain:
            return "uncertain"
        if span._.is_hypothetical:
            return self.hypothetical_as
        return "present"

    def predict(self, examples: Sequence[dict]) -> list[str]:
        preds: list[str | None] = [None] * len(examples)
        by_sentence: dict[tuple[str, str], list[int]] = {}
        for i, x in enumerate(examples):
            by_sentence.setdefault((x["doc_id"], x["sentence"]), []).append(i)
        for (_, sentence), idx in by_sentence.items():
            # spaCy forbids overlapping entities, so split them into layers of
            # non-overlapping spans and run ConText once per layer.
            layers: list[list[int]] = []
            for i in sorted(idx, key=lambda i: (examples[i]["start"], -examples[i]["end"])):
                for layer in layers:
                    if all(examples[i]["start"] >= examples[j]["end"]
                           or examples[i]["end"] <= examples[j]["start"] for j in layer):
                        layer.append(i)
                        break
                else:
                    layers.append([i])
            for layer in layers:
                doc = self.nlp.make_doc(sentence)
                for t in doc:  # input is already one sentence
                    t.is_sent_start = t.i == 0
                spans = []
                for i in layer:
                    span = doc.char_span(examples[i]["start"], examples[i]["end"],
                                         label="TARGET", alignment_mode="expand")
                    if span is None:
                        raise ValueError(f"cannot align entity {examples[i]!r}")
                    spans.append((i, span))
                doc.ents = [s for _, s in spans]
                doc = self.context(doc)
                by_offsets = {(e.start_char, e.end_char): e for e in doc.ents}
                for i, span in spans:
                    preds[i] = self._label(by_offsets[(span.start_char, span.end_char)])
        assert all(p is not None for p in preds)
        return preds  # type: ignore[return-value]
