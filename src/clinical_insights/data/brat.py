"""Read brat standoff annotations (MACCROBAT2020).

A brat document is two files:
  doc.txt  the raw text (MACCROBAT: one sentence per line)
  doc.ann  one annotation per line, e.g.
           T3<TAB>Sign_symptom 16 26<TAB>chest pain   entity span (id, type, start, end, text)
           E2<TAB>Sign_symptom:T3                     event whose trigger is span T3
           A1<TAB>POLARITY E2 NEG                     attribute on event E2: negated
  Offsets are character positions in doc.txt, end-exclusive.
  A discontinuous span lists several fragments: "Biological_structure 5 9;20 23".

Reused from biomedical-ner-v2 (T-line parsing only). Phase 1 adds the E and
A lines, which carry the negation / uncertainty labels for context detection.
"""
from __future__ import annotations

from dataclasses import dataclass

# Reasons a span can be dropped. Constants so reports and tests can count them
# without typos.
DISCONTINUOUS = "discontinuous"


@dataclass(frozen=True)
class Span:
    id: str
    label: str
    start: int  # character offset, inclusive
    end: int    # character offset, exclusive


@dataclass(frozen=True)
class Dropped:
    id: str
    label: str
    reason: str


def parse_ann(ann: str) -> tuple[list[Span], list[Dropped]]:
    """Parse the T (text-bound) lines of a .ann file.

    Offsets are trusted; the surface-text column is ignored (it can contain
    tabs). Discontinuous spans are returned as Dropped(reason=DISCONTINUOUS);
    whether context detection can use them is a phase 1 decision.
    """
    spans: list[Span] = []
    dropped: list[Dropped] = []
    for line in ann.splitlines():
        if not line.startswith("T"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"malformed T line: {line!r}")
        tid, middle = parts[0], parts[1]  # columns 3+ are surface text: ignored
        label, _, offsets = middle.partition(" ")
        fragments = offsets.split(";")
        if len(fragments) > 1:
            dropped.append(Dropped(tid, label, DISCONTINUOUS))
            continue
        start, end = (int(x) for x in fragments[0].split())
        spans.append(Span(tid, label, start, end))
    return spans, dropped


@dataclass(frozen=True)
class Event:
    id: str       # "E4"
    type: str     # "Sign_symptom"
    trigger: str  # id of the T span that is the event's text, "T7"


@dataclass(frozen=True)
class Attribute:
    id: str      # "A1"
    name: str    # "POLARITY" or "TREND" in MACCROBAT
    target: str  # id of the annotated event, "E35"
    value: str   # "NEG", "UNCERTAIN", "INC", ...


def parse_events(ann: str) -> list[Event]:
    """Parse E lines: "E4<TAB>Sign_symptom:T7 ".

    MACCROBAT events have a trigger and no arguments (checked on all 14,368);
    anything else is rejected rather than half-read.
    """
    events = []
    for line in ann.splitlines():
        if not line.startswith("E"):
            continue
        eid, body = line.split("\t")[:2]
        args = body.split()
        if len(args) != 1:
            raise ValueError(f"event with arguments is not supported: {line!r}")
        etype, _, trigger = args[0].partition(":")
        events.append(Event(eid, etype, trigger))
    return events


def parse_attributes(ann: str) -> list[Attribute]:
    """Parse A lines: "A1<TAB>POLARITY E35 NEG"."""
    attributes = []
    for line in ann.splitlines():
        if not line.startswith("A"):
            continue
        aid, body = line.split("\t")[:2]
        parts = body.split()
        if len(parts) != 3:
            raise ValueError(f"expected 'NAME TARGET VALUE': {line!r}")
        attributes.append(Attribute(aid, *parts))
    return attributes
