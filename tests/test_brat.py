"""brat parser tests (reused from biomedical-ner-v2)."""
from clinical_insights.data.brat import DISCONTINUOUS, Dropped, Span, parse_ann


def test_parse_ann_reads_a_literal_brat_line():
    text = "Patient reports chest pain."
    assert text[16:26] == "chest pain"  # the fixture itself is right
    spans, dropped = parse_ann("T1\tSign_symptom 16 26\tchest pain\n")
    assert spans == [Span("T1", "Sign_symptom", 16, 26)]
    assert dropped == []


def test_parse_ann_ignores_events_relations_attributes_and_notes():
    ann = "\n".join([
        "T1\tSign_symptom 16 26\tchest pain",
        "E1\tSign_symptom:T1",
        "R1\tMODIFY Arg1:T2 Arg2:T1",
        "A1\tPOLARITY E1 NEG",
        "*\tOVERLAP T1 T2",
        "#1\tAnnotatorNotes T1\tsome free-text note",
    ])
    spans, dropped = parse_ann(ann)
    assert [s.id for s in spans] == ["T1"]
    assert dropped == []


def test_parse_ann_survives_a_tab_inside_the_surface_text():
    # Real MACCROBAT2020 line (25661749.ann): the surface column contains a
    # tab and U+2005 spaces. Offsets are the source of truth.
    spans, _ = parse_ann("T145\tDosage 2837 2841\t8 mg\t ")
    assert spans == [Span("T145", "Dosage", 2837, 2841)]


def test_parse_ann_drops_discontinuous_spans_with_a_reason():
    # "left ... arm": two fragments with a gap between them.
    spans, dropped = parse_ann("T7\tBiological_structure 0 4;12 15\tleft arm")
    assert spans == []
    assert dropped == [Dropped("T7", "Biological_structure", DISCONTINUOUS)]
