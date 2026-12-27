"""The API with fake engines: validation, model choice, warnings, the response schema and
the inference lock. No model download; the real lifespan runs with a fake loader."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

from clinical_insights.serve.app import Registry, create_app
from clinical_insights.serve.schemas import MAX_ITEMS, MAX_SENTENCE_CHARS
from clinical_insights.serve.settings import Settings

SENT = "The patient denied chest pain."
PAIN = {"sentence": SENT, "start": SENT.index("chest"), "end": SENT.index(".")}


class FakeEngine:
    """'absent' when a negation word precedes the span, else 'present'. Records calls and
    the most calls it ever saw running at once."""

    def __init__(self, name: str, delay: float = 0.0):
        self.info = {"name": name, "repo": f"test/{name}", "revision": "abc1234",
                     "engine": "fake", "parameters": 10}
        self.delay, self.calls, self.active, self.max_active = delay, [], 0, 0
        self._count = threading.Lock()

    def predict(self, items):
        with self._count:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        self.calls.append(items)
        with self._count:
            self.active -= 1
        out = []
        for it in items:
            absent = "denied" in it["sentence"][:it["start"]]
            p = {"present": 0.1, "absent": 0.8, "uncertain": 0.1} if absent else \
                {"present": 0.8, "absent": 0.1, "uncertain": 0.1}
            out.append({"label": max(p, key=p.get), "scores": p})
        return out


@pytest.fixture
def engines():
    return {"teacher": FakeEngine("teacher"), "student": FakeEngine("student")}


@pytest.fixture
def client(engines):
    app = create_app(load=lambda settings: Registry(engines, "teacher"))
    with TestClient(app) as c:  # `with` runs the lifespan (startup and shutdown)
        yield c


def post(client, items, **extra):
    return client.post("/context", json={"items": items, **extra})


def test_batch_keeps_order_and_returns_model_info(client, engines):
    other = {"sentence": "Chest pain resolved.", "start": 0, "end": 10}
    r = post(client, [PAIN, other])
    assert r.status_code == 200
    body = r.json()
    assert [x["label"] for x in body["results"]] == ["absent", "present"]
    assert body["model"] == engines["teacher"].info
    assert set(body["results"][0]["scores"]) == {"present", "absent", "uncertain"}
    assert engines["teacher"].calls == [[PAIN, other]]  # one engine call per request


def test_default_is_teacher_and_student_is_opt_in(client, engines):
    assert post(client, [PAIN]).json()["model"]["name"] == "teacher"
    assert post(client, [PAIN], model="student").json()["model"]["name"] == "student"
    assert len(engines["student"].calls) == 1


def test_unknown_model_is_400_and_names_the_loaded_ones(client):
    r = post(client, [PAIN], model="large")
    assert r.status_code == 400
    assert "student" in r.json()["detail"] and "teacher" in r.json()["detail"]


@pytest.mark.parametrize("item", [
    {**PAIN, "start": 10, "end": 10},                    # empty span
    {**PAIN, "start": 12, "end": 10},                    # reversed
    {**PAIN, "end": len(SENT) + 1},                      # past the end
    {**PAIN, "start": -1},                               # negative
    {"sentence": "a  b", "start": 1, "end": 3},          # whitespace only
    {"sentence": "", "start": 0, "end": 1},              # empty sentence
    {"sentence": "x" * (MAX_SENTENCE_CHARS + 1), "start": 0, "end": 1},
    {**PAIN, "begin": 3},                                # unknown field
    {"sentence": SENT, "start": 18},                     # missing end
], ids=["empty", "reversed", "past_end", "negative", "blank", "no_sentence", "too_long",
        "extra_field", "missing_end"])
def test_bad_items_are_422_before_any_model_call(client, engines, item):
    r = post(client, [item])
    assert r.status_code == 422
    assert engines["teacher"].calls == []


@pytest.mark.parametrize("n", [0, MAX_ITEMS + 1])
def test_batch_size_limits(client, n):
    assert post(client, [PAIN] * n).status_code == 422


def test_largest_batch_is_accepted(client):
    assert len(post(client, [PAIN] * MAX_ITEMS).json()["results"]) == MAX_ITEMS


def test_warning_when_the_span_starts_with_a_negation_word(client):
    swallowed = {"sentence": SENT, "start": SENT.index("denied"), "end": SENT.index(".")}
    no_pain = {"sentence": "No chest pain.", "start": 0, "end": 13}
    results = post(client, [PAIN, swallowed, no_pain]).json()["results"]
    assert [x["warnings"] for x in results] == [
        [], ["span_starts_with_negation"], ["span_starts_with_negation"]]


def test_entity_text_instead_of_offsets(client, engines):
    r = post(client, [{"sentence": SENT, "entity": "Chest Pain"}])
    assert r.status_code == 200
    res = r.json()["results"][0]
    assert (res["start"], res["end"], res["entity"]) == (PAIN["start"], PAIN["end"], "chest pain")
    assert engines["teacher"].calls == [[PAIN]]  # the engine sees offsets only


def test_repeated_entity_needs_an_occurrence(client):
    s = "No fever on admission, but fever on day 3."
    r = post(client, [{"sentence": s, "entity": "fever"}])
    assert r.status_code == 422 and "occurs 2 times" in r.text and "(27, 32)" in r.text
    second = post(client, [{"sentence": s, "entity": "fever", "occurrence": 2}]).json()
    assert second["results"][0]["start"] == 27


@pytest.mark.parametrize("item,message", [
    ({"sentence": SENT, "entity": "cough"}, "not found"),
    ({"sentence": SENT, "entity": "pain", "occurrence": 2}, "occurs 1 time"),
    ({**PAIN, "entity": "chest pain"}, "not both"),
    ({**PAIN, "occurrence": 1}, "only applies with entity"),
    ({"sentence": SENT}, "give start and end, or entity"),
])
def test_entity_mode_errors(client, item, message):
    r = post(client, [item])
    assert r.status_code == 422 and message in r.text


def test_spans_endpoint_needs_no_model():
    app = create_app(load=lambda settings: Registry({}, "teacher"))
    c = TestClient(app)  # lifespan not run: no models, /spans still works
    r = c.post("/spans", json={"sentence": "No fever on admission, but fever on day 3.",
                               "entity": "fever"})
    assert r.json() == {"matches": [{"start": 3, "end": 8, "text": "fever"},
                                    {"start": 27, "end": 32, "text": "fever"}]}


def test_models_and_health(client):
    m = client.get("/models").json()
    assert m["default"] == "teacher"
    assert [x["name"] for x in m["models"]] == ["teacher", "student"]
    assert client.get("/health").json() == {"status": "ok", "models": ["student", "teacher"]}


def test_503_when_models_are_not_loaded():
    app = create_app(load=lambda settings: Registry({}, "teacher"))
    c = TestClient(app)  # no `with`: the lifespan never ran, so nothing is loaded
    assert c.get("/health").status_code == 503


def test_inference_runs_one_batch_at_a_time(engines):
    engines["teacher"].delay = 0.05
    app = create_app(load=lambda settings: Registry(engines, "teacher"))
    with TestClient(app) as c:
        threads = [threading.Thread(target=post, args=(c, [PAIN])) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert len(engines["teacher"].calls) == 6
    assert engines["teacher"].max_active == 1


def test_settings_from_env():
    s = Settings.from_env({"CONTEXT_MODELS": "student, teacher", "CONTEXT_THREADS": "4",
                           "CONTEXT_STUDENT_PATH": "some/folder"})
    assert s.models == ("student", "teacher") and s.default == "teacher"
    assert s.threads == 4 and s.local_paths == {"student": "some/folder"}
    assert Settings.from_env({}).models == ("teacher",)
    assert Settings.from_env({"CONTEXT_MODELS": "student"}).default == "student"
    with pytest.raises(ValueError):
        Settings.from_env({"CONTEXT_MODELS": "teacher,large"})


def test_settings_engine_and_batch_size():
    assert Settings.from_env({}).engine == "onnx"  # the step 3 decision
    assert Settings.from_env({}).batch_size == 32
    s = Settings.from_env({"CONTEXT_ENGINE": " PyTorch ", "CONTEXT_BATCH_SIZE": "1"})
    assert s.engine == "pytorch" and s.batch_size == 1
    with pytest.raises(ValueError, match="CONTEXT_ENGINE"):
        Settings.from_env({"CONTEXT_ENGINE": "tensorrt"})
    with pytest.raises(ValueError, match="CONTEXT_BATCH_SIZE"):
        Settings.from_env({"CONTEXT_BATCH_SIZE": "0"})
