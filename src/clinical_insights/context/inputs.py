"""Turn (sentence, entity span) into model inputs. No torch here, so it is
testable anywhere and reusable by the API later.

The entity is wrapped in marker tokens, which are added to the tokenizer as
special tokens (one token each, never split):

    "no recurrence of [E] palpitations [/E] at follow-up"

The classifier reads the hidden state at [E]. With one-token-ish entities
(median 1) this is the standard "entity start" representation.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

E_START, E_END = "[E]", "[/E]"


def mark_entity(sentence: str, start: int, end: int) -> str:
    return f"{sentence[:start]}{E_START} {sentence[start:end]} {E_END}{sentence[end:]}"


def encode(tokenizer, sentence: str, start: int, end: int, max_length: int = 192) -> dict:
    """Token ids with markers, cropped to max_length around the entity if needed."""
    ids = tokenizer(mark_entity(sentence, start, end), add_special_tokens=False)["input_ids"]
    e_start = tokenizer.convert_tokens_to_ids(E_START)
    e_end = tokenizer.convert_tokens_to_ids(E_END)
    i, j = ids.index(e_start), ids.index(e_end)
    room = max_length - 2  # [CLS] and [SEP]
    if len(ids) > room:
        # Centre the window on the entity, then shift it inside the sequence.
        lo = max(0, min((i + j) // 2 - room // 2, len(ids) - room))
        lo = min(lo, i)                   # keep [E]
        lo = max(lo, j + 1 - room)        # keep [/E] (entities are short)
        ids = ids[lo:lo + room]
        i -= lo
    ids = [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "e_index": i + 1}


def learning_curve_subset(train: Sequence[dict], n: int, seed: int) -> list[dict]:
    """A random sample of n training examples.

    One shuffle per seed, then take the first n: for a given seed the 100-example
    set contains the 50-example set, like an annotator labelling more examples.
    Random examples, not stratified: a real annotation budget gets whatever
    label mix it gets, including (at n=50) maybe no 'uncertain' at all.
    """
    order = list(train)
    random.Random(seed).shuffle(order)
    return order[:n]
