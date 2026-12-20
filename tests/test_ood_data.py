"""Out-of-domain data: BioScope XML flattening, silver labels, NegEx parsing."""
import xml.etree.ElementTree as ET

from clinical_insights.data.ood import flatten_sentence, negex_examples, silver_label

XML = ('<sentence id="S1.6">When cells were infected, <xcope id="X1"><cue type="negation" '
       'ref="X1">no</cue> induction of <xcope id="X2"><cue type="speculation" ref="X2">possible'
       '</cue> NF-KB</xcope> was detected</xcope>, unlike before.</sentence>')


def test_flatten_keeps_text_and_offsets_of_nested_scopes_and_cues():
    s = flatten_sentence(ET.fromstring(XML))
    text = s["text"]
    assert text == ("When cells were infected, no induction of possible NF-KB was detected, "
                    "unlike before.")
    scopes = {t: text[a:b] for a, b, t in s["scopes"]}
    assert scopes == {"negation": "no induction of possible NF-KB was detected",
                      "speculation": "possible NF-KB"}
    assert sorted(text[a:b] for a, b, _ in s["cues"]) == ["no", "possible"]


def test_silver_label_rules():
    s = flatten_sentence(ET.fromstring(XML))
    t = s["text"]

    def label(word):
        a = t.index(word)
        return silver_label(s, a, a + len(word))
    assert label("NF-KB") == "uncertain"      # speculation wins (hedged negation -> uncertain)
    assert label("induction") == "absent"
    assert label("cells") == "present"
    assert label("possible") is None          # overlaps a cue: dropped
    a = t.index("infected, no")
    assert silver_label(s, a, a + len("infected, no induction")) is None  # crosses a scope edge


def test_negex_rows_become_examples():
    rows = [["line number", "Condition", "sentence", "negation_status", "temporality", "exp"],
            ["1", "edema", "Extremities reveal no peripheral cyanosis or EDEMA.", "Negated",
             "Recent", "Patient"],
            ["2", "fever", "Fever resolved; fever again later.", "Affirmed", "Recent", "Patient"],
            ["3", "rash", "No skin findings.", "Affirmed", "Recent", "Patient"]]
    xs, dropped = negex_examples(rows)
    assert [(x["entity"], x["label"]) for x in xs] == [("EDEMA", "absent"), ("Fever", "present")]
    assert xs[1]["start"] == 0 and xs[1]["multiple_matches"]   # first occurrence is used
    assert dropped == {"concept_not_in_sentence": 1}
    assert len({x["doc_id"] for x in xs}) == 2                  # one cluster per sentence
