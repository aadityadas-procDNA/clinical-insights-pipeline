"""Rule baselines for context detection.

MajorityBaseline  always "present": the floor every method must beat.
ConTextBaseline   medspaCy's ConText with its default rule set (102 rules).
ExtendedConText   ConText plus rules derived from its errors on the TRAIN split.

ConText in one paragraph: a list of trigger phrases ("no", "possible",
"history of", ...), each with a category and a direction (forward, backward
or both). A trigger's scope runs from the trigger in its direction until a
terminator ("but", "however", ...) or the sentence end; every target entity
in the scope gets the trigger's category.
"""
from __future__ import annotations

from collections.abc import Sequence

import medspacy
from spacy.tokens import Span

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

    def _label(self, span, example: dict) -> str:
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
            # non-overlapping spans and run ConText once per layer. Overlap is
            # judged on the TOKEN spans spaCy will use ("expand" widens a span to
            # whole tokens), not on characters: two character-disjoint spans can
            # share a token.
            probe = self.nlp.make_doc(sentence)
            tokens: dict[int, tuple[int, int]] = {}
            for i in idx:
                span = probe.char_span(examples[i]["start"], examples[i]["end"],
                                       alignment_mode="expand")
                if span is None:
                    raise ValueError(f"cannot align entity {examples[i]!r}")
                tokens[i] = (span.start, span.end)
            layers: list[list[int]] = []
            for i in sorted(idx, key=lambda i: (tokens[i][0], -tokens[i][1])):
                for layer in layers:
                    if all(tokens[i][0] >= tokens[j][1] or tokens[i][1] <= tokens[j][0]
                           for j in layer):
                        layer.append(i)
                        break
                else:
                    layers.append([i])
            for layer in layers:
                doc = self.nlp.make_doc(sentence)
                for t in doc:  # input is already one sentence
                    t.is_sent_start = t.i == 0
                spans = [(i, Span(doc, *tokens[i], label="TARGET")) for i in layer]
                doc.ents = [s for _, s in spans]
                doc = self.context(doc)
                by_offsets = {(e.start_char, e.end_char): e for e in doc.ents}
                for i, span in spans:
                    found = by_offsets[(span.start_char, span.end_char)]
                    preds[i] = self._label(found, examples[i])
        assert all(p is not None for p in preds)
        return preds  # type: ignore[return-value]


# Rules added from ConText's errors on the TRAIN split (never dev or test).
# Inclusion: the phrase sits within 4 tokens of >= 4 missed entities, and in
# >= 30% of (missed + correctly-present) entities that have it nearby.
# Function words that passed the filter only through scope ("or", "further",
# "and she") are left out. Comment = missed / (missed + present) on train.
EXTRA_RULES = [
    # absent, trigger before the entity
    ("refused", "NEGATED_EXISTENCE", "FORWARD"),         # 7/7
    ("neither", "NEGATED_EXISTENCE", "FORWARD"),         # 7/8
    ("resolution of", "NEGATED_EXISTENCE", "FORWARD"),   # 6/7
    ("removal of", "NEGATED_EXISTENCE", "FORWARD"),      # 4/5
    # absent, trigger after the entity ("the rash resolved")
    ("resolved", "NEGATED_EXISTENCE", "BACKWARD"),       # 14/16
    ("discontinued", "NEGATED_EXISTENCE", "BACKWARD"),   # 8/10
    ("disappeared", "NEGATED_EXISTENCE", "BACKWARD"),    # 7/7
    ("stopped", "NEGATED_EXISTENCE", "BACKWARD"),        # 5/6
    ("relieved", "NEGATED_EXISTENCE", "BACKWARD"),       # 5/6
    ("removed", "NEGATED_EXISTENCE", "BACKWARD"),        # 4/4
    ("excluded", "NEGATED_EXISTENCE", "BACKWARD"),       # 4/6
    # uncertain
    ("suspicion of", "POSSIBLE_EXISTENCE", "FORWARD"),   # 6/9
    ("suspected", "POSSIBLE_EXISTENCE", "BACKWARD"),     # 4/4 ("X was suspected")
    ("risk", "HYPOTHETICAL", "FORWARD"),                 # 4/5
]

# The default "was not" rule only looks FORWARD ("was not febrile"). On train,
# "X was/were not <verb>" (observed, found, used, received, ...) missed 23
# negations, against 13 present entities with the same pattern after them.
# The verbs are too varied for a phrase list, so the rule is REPLACED by a
# bidirectional one. Adding a second, backward rule does not work: medspaCy
# prunes overlapping triggers and keeps only one.
WAS_NOT_PATTERN = [{"LOWER": {"IN": ["was", "were", "is", "are", "can"]}},
                   {"LOWER": {"IN": ["not", "n't"]}}]

# Types whose ConText negations were mostly wrong on TRAIN (false >= 3x true):
# MACCROBAT negates the finding, not the test or event around it, e.g.
# "no evidence of recurrence on [CT]": CT was done, so it stays present.
NO_NEGATION_TYPES = {
    "Diagnostic_procedure",  # 186 false / 7 true
    "Clinical_event",        # 29 / 5
    "Coreference",           # 10 / 0
}


class ExtendedConText(ConTextBaseline):
    def __init__(self, triggers: bool = True, type_rule: bool = True):
        super().__init__(hypothetical_as="uncertain")
        from medspacy.context import ConTextRule
        self.type_rule = type_rule
        if triggers:
            rules = [r for r in self.context.rules if r.literal != "was not"]
            assert len(rules) == len(self.context.rules) - 1, "default 'was not' rule not found"
            rules.append(ConTextRule("was not", "NEGATED_EXISTENCE", pattern=WAS_NOT_PATTERN,
                                     direction="BIDIRECTIONAL"))
            rules += [ConTextRule(lit, cat, direction=d) for lit, cat, d in EXTRA_RULES]
            self.nlp.remove_pipe("medspacy_context")
            self.context = self.nlp.add_pipe("medspacy_context", config={"rules": None})
            self.context.add(rules)
        self.name = f"context_extended(triggers={triggers}, type_rule={type_rule})"

    def _label(self, span, example: dict) -> str:
        if self.type_rule and span._.is_negated and example.get("entity_type") in NO_NEGATION_TYPES:
            if span._.is_uncertain or span._.is_hypothetical:
                return "uncertain"
            return "present"
        return super()._label(span, example)
