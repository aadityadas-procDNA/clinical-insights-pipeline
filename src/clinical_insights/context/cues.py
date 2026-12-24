"""Fixed cue-word lists, with no heavy imports, so the API can use them without spaCy."""

# Textbook negation words. Fixed list, chosen before looking at results (phase 4).
# Used by the evaluation's "vocabulary" subset, the span-robustness check and the
# API's span_starts_with_negation warning.
STANDARD_NEGATION = frozenset({"no", "not", "without", "denies", "denied", "negative", "neither",
                               "nor", "never"})
