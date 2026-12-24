"""Finding an entity's span from its text."""
import pytest

from clinical_insights.serve.spans import find_spans

TWO_FEVERS = "No fever on admission, but fever on day 3."


def test_finds_every_occurrence_left_to_right():
    assert find_spans(TWO_FEVERS, "fever") == [
        {"start": 3, "end": 8, "text": "fever"}, {"start": 27, "end": 32, "text": "fever"}]


def test_case_insensitive_and_returns_the_sentence_text():
    s = "Chest pain resolved."
    assert find_spans(s, "chest pain") == [{"start": 0, "end": 10, "text": "Chest pain"}]


@pytest.mark.parametrize("sentence,entity", [
    ("The pain was painful.", "pain"),           # only the whole word, not inside "painful"
    ("Old myocardial infarct.", "ct"),
])
def test_whole_words_only(sentence, entity):
    assert [m["text"] for m in find_spans(sentence, entity)] == [entity] * (entity == "pain")


def test_whitespace_runs_match_and_punctuation_edges_work():
    assert find_spans("chest   pain", "chest pain")[0]["end"] == 12
    assert find_spans("level of IL-6 (high)", "IL-6")[0]["start"] == 9
    assert find_spans("dose (5 mg) given", "(5 mg)") == [{"start": 5, "end": 11, "text": "(5 mg)"}]


def test_no_match_and_blank_entity():
    assert find_spans("No fever.", "cough") == []
    assert find_spans("No fever.", "   ") == []
