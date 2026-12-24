"""Find an entity's character span in a sentence, so callers can name the entity instead of
counting characters.

    python -m clinical_insights.serve.spans "No fever on admission, but fever on day 3." fever
    # [{"start": 3, "end": 8, "text": "fever"}, {"start": 27, "end": 32, "text": "fever"}]

Matching rules:
- case-insensitive ("Chest pain" finds "chest pain");
- whole words at the edges: "pain" does not match inside "painful", "ct" not inside "infarct";
- any run of whitespace in the entity matches any run in the sentence.
The API refuses to guess when an entity occurs more than once: the two mentions can have
different answers (above, the first fever is absent and the second present).
"""
from __future__ import annotations

import json
import re
import sys


def find_spans(sentence: str, entity: str) -> list[dict]:
    """Every non-overlapping match, left to right: [{"start", "end", "text"}]."""
    words = entity.split()
    if not words:
        return []
    body = r"\s+".join(re.escape(w) for w in words)
    left = r"(?<!\w)" if re.match(r"\w", words[0]) else ""
    right = r"(?!\w)" if re.search(r"\w$", words[-1]) else ""
    return [{"start": m.start(), "end": m.end(), "text": m.group()}
            for m in re.finditer(left + body + right, sentence, flags=re.IGNORECASE)]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('usage: python -m clinical_insights.serve.spans "<sentence>" "<entity>"')
    print(json.dumps(find_spans(sys.argv[1], sys.argv[2])))
