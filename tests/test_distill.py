"""Distillation pieces: the loss, document folds, layer truncation, the training
loop and the teacher-signal report. Tiny random BERT, offline, CPU, seconds."""
import math

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402
from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from clinical_insights.context import LABELS  # noqa: E402
from clinical_insights.context.distill import (  # noqa: E402
    distill_loss,
    document_folds,
    fit,
    fold_counts,
    logits_for,
    signal_report,
    truncate_layers,
)
from clinical_insights.context.inputs import E_END, E_START  # noqa: E402
from clinical_insights.context.model import (  # noqa: E402
    ContextClassifier,
    MarkerClassifier,
    save_classifier,
)

# ------------------------------------------------------------------ loss


@pytest.fixture
def logits():
    g = torch.Generator().manual_seed(0)
    return (torch.randn(8, 3, generator=g), torch.randn(8, 3, generator=g) * 4,
            torch.randint(0, 3, (8,), generator=g))


def test_alpha_zero_is_plain_cross_entropy(logits):
    s, t, y = logits
    assert torch.allclose(distill_loss(s, t, y, temperature=4.0, alpha=0.0), F.cross_entropy(s, y))
    assert torch.allclose(distill_loss(s, None, y, temperature=4.0, alpha=0.0),
                          F.cross_entropy(s, y))


def test_alpha_one_is_scaled_kl_to_the_teacher(logits):
    s, t, y = logits
    T = 2.0
    p_t = F.softmax(t / T, -1)
    kl = (p_t * (p_t.log() - F.log_softmax(s / T, -1))).sum(-1).mean()
    assert torch.allclose(distill_loss(s, t, y, temperature=T, alpha=1.0), T * T * kl, atol=1e-6)


def test_student_equal_to_teacher_has_zero_kl(logits):
    s, _, y = logits
    loss = distill_loss(s, s.clone(), y, temperature=3.0, alpha=1.0)
    assert loss.item() == pytest.approx(0, abs=1e-6)


def test_t_squared_keeps_the_gradient_scale(logits):
    """With the T^2 factor the gradient wrt the student logits is T * (p_s - p_t) / batch,
    where p = softmax(logits / T): it does not vanish as 1/T^2 when T grows."""
    s, t, y = logits
    for T in (1.0, 2.0, 4.0):
        s_ = s.clone().requires_grad_(True)
        distill_loss(s_, t, y, temperature=T, alpha=1.0).backward()
        expected = T * (F.softmax(s / T, -1) - F.softmax(t / T, -1)) / len(s)
        assert torch.allclose(s_.grad, expected, atol=1e-6)


def test_loss_rejects_bad_settings(logits):
    s, t, y = logits
    with pytest.raises(ValueError):
        distill_loss(s, t, y, temperature=0.0, alpha=0.5)
    with pytest.raises(ValueError):
        distill_loss(s, t, y, temperature=2.0, alpha=1.5)


# ------------------------------------------------------------------ folds


def _corpus(n_docs=40, seed=1):
    import random
    rng = random.Random(seed)
    xs = []
    for d in range(n_docs):
        for j in range(rng.randint(20, 90)):
            r = rng.random()
            lab = "uncertain" if r < 0.02 else "absent" if r < 0.11 else "present"
            xs.append({"id": f"{d}-{j}", "doc_id": f"doc{d}", "label": lab})
    return xs


def test_every_document_lands_in_exactly_one_fold():
    xs = _corpus()
    folds = document_folds(xs, k=5, seed=0)
    assert set(folds) == {x["doc_id"] for x in xs}
    assert set(folds.values()) == set(range(5))
    counts = fold_counts(xs, folds)
    assert sum(c["examples"] for c in counts) == len(xs)
    assert sum(c["documents"] for c in counts) == len(folds)


def test_rare_labels_are_spread_across_folds():
    xs = _corpus()
    counts = fold_counts(xs, document_folds(xs, k=5, seed=0))
    per_doc = max(sum(x["label"] == "uncertain" for x in xs if x["doc_id"] == d)
                  for d in {x["doc_id"] for x in xs})
    unc = [c["uncertain"] for c in counts]
    assert min(unc) > 0
    assert max(unc) - min(unc) <= per_doc  # greedy placement: within one document's worth


def test_fold_sizes_are_balanced_too():
    # Regression: documents without 'uncertain' must not all pile into one fold.
    xs = _corpus()
    sizes = [c["examples"] for c in fold_counts(xs, document_folds(xs, k=5, seed=0))]
    biggest_doc = max(sum(x["doc_id"] == d for x in xs) for d in {x["doc_id"] for x in xs})
    assert max(sizes) - min(sizes) <= biggest_doc


def test_folds_are_reproducible_and_seed_dependent():
    xs = _corpus()
    assert document_folds(xs, 5, seed=0) == document_folds(xs, 5, seed=0)
    assert document_folds(xs, 5, seed=0) != document_folds(xs, 5, seed=1)


# ------------------------------------------------------------------ model pieces

WORDS = ["the", "patient", "reported", "no", "recurrence", "of", "palpitations", "at",
         "follow", "-", "up", ".", "fever", "denies", "possible", "pneumonia", "has", "cough"]


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    t = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    t.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
    return t


def _tiny(tok, layers=4, seed=0):
    torch.manual_seed(seed)
    enc = BertModel(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=layers,
                               num_attention_heads=2, intermediate_size=64,
                               max_position_embeddings=64), add_pooling_layer=False)
    return MarkerClassifier(enc).eval()


def _examples(n=24):
    base = [("The patient has cough .", "cough", "present"),
            ("Denies fever .", "fever", "absent"),
            ("possible pneumonia .", "pneumonia", "uncertain"),
            ("no recurrence of palpitations at follow - up .", "palpitations", "absent")]
    xs = []
    for i in range(n):
        s, ent, lab = base[i % len(base)]
        xs.append({"id": f"x{i}", "doc_id": f"d{i % 6}", "sentence": s,
                   "start": s.index(ent), "end": s.index(ent) + len(ent), "label": lab})
    return xs


def test_truncation_keeps_the_chosen_layers_exactly(tok):
    model = _tiny(tok, layers=4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    truncate_layers(model.encoder, [0, 2])
    after = model.state_dict()
    assert model.encoder.config.num_hidden_layers == 2
    assert len(model.encoder.encoder.layer) == 2
    for k, v in after.items():
        src = k.replace("encoder.layer.1.", "encoder.layer.2.")  # new layer 1 = old layer 2
        assert torch.equal(v, before[src]), k
    assert not any(".layer.3." in k for k in after)


def test_truncation_rejects_bad_layer_lists(tok):
    for keep in ([], [2, 0], [0, 4], [1, 1]):
        with pytest.raises(ValueError):
            truncate_layers(_tiny(tok, layers=4).encoder, keep)


def test_truncated_student_saves_and_loads(tok, tmp_path):
    model = truncate_layers(_tiny(tok, layers=4).encoder, [1, 3])
    clf = MarkerClassifier(model).eval()
    save_classifier(clf, tok, tmp_path, base_model="tiny-test-bert", max_length=32)
    loaded = ContextClassifier.load(tmp_path, device="cpu")
    assert loaded.model.encoder.config.num_hidden_layers == 2
    x = _examples(4)
    direct = torch.tensor(logits_for(clf, tok, x, 32, torch.device("cpu"))).softmax(-1)
    via = torch.tensor([[p["scores"][lab] for lab in LABELS] for p in loaded.predict(x)])
    assert torch.allclose(direct, via, atol=1e-5)


def test_fit_runs_and_distillation_moves_the_student_towards_the_teacher(tok):
    xs = _examples(24)
    # A "teacher" that is confidently 'uncertain' about everything: a pure-KL student
    # (alpha = 1) should drift towards it, whatever the gold labels say.
    teacher = {x["id"]: [-3.0, -3.0, 5.0] for x in xs}
    model = _tiny(tok, layers=2)
    res = fit(model, tok, xs, xs[:8], epochs=3, lr=5e-3, batch_size=8, max_length=32,
              device=torch.device("cpu"), teacher=teacher, temperature=2.0, alpha=1.0)
    assert [h["epoch"] for h in res["history"]] == [1, 2, 3]
    assert res["kept_epoch"] == 3  # select="last"
    probs = torch.tensor(logits_for(model, tok, xs, 32, torch.device("cpu"))).softmax(-1)
    assert probs[:, LABELS.index("uncertain")].mean() > 0.5


def test_fit_best_dev_restores_the_kept_epoch(tok):
    xs = _examples(24)
    model = _tiny(tok, layers=2)
    res = fit(model, tok, xs, xs[:8], epochs=3, lr=5e-3, batch_size=8, max_length=32,
              device=torch.device("cpu"), select="best_dev")
    best = max(res["history"], key=lambda h: h["dev_macro_f1"])["dev_macro_f1"]
    assert res["dev"]["macro_f1"] == best
    from clinical_insights.context.metrics import report
    preds = [LABELS[max(range(3), key=lg.__getitem__)]
             for lg in logits_for(model, tok, xs[:8], 32, torch.device("cpu"))]
    assert report([x["label"] for x in xs[:8]], preds)["macro_f1"] == pytest.approx(best)


def test_fit_needs_a_teacher_for_alpha_above_zero(tok):
    with pytest.raises(ValueError):
        fit(_tiny(tok, layers=2), tok, _examples(8), _examples(4), epochs=1, alpha=0.5)


# ------------------------------------------------------------------ signal report


def test_signal_report_counts_runner_up_and_confidence():
    gold = ["present", "present", "absent", "uncertain"]
    logits = [[9.0, 0.0, 0.0],      # right, near one-hot
              [0.0, 2.0, 1.9],      # wrong: says absent, gold present is 3rd -> not runner-up
              [3.0, 0.0, -1.0],     # wrong: says present, gold absent is runner-up
              [0.0, -5.0, 0.5]]     # right
    r = signal_report(gold, logits)
    assert r["n"] == 4 and r["accuracy"] == 0.5 and r["errors"] == 2
    assert r["errors_gold_is_runner_up"] == 1
    m = r["other_label_mass"]
    assert m["gold_present"]["n"] == 2 and m["gold_uncertain"]["n"] == 1
    # other-label mass of the two right answers; the median of two values is their mean
    first = 2 * math.exp(-9) / (1 + 2 * math.exp(-9))
    fourth = (1 + math.exp(-5)) / (1 + math.exp(-5) + math.exp(0.5))
    assert m["right"]["median"] == pytest.approx((first + fourth) / 2)
    # flattening with T makes the other labels' mass grow
    assert m["all"]["median_at_T4"] > m["all"]["median_at_T2"] > m["all"]["median"]
    assert "calibration_temperature" in r
    assert "calibration_temperature" not in signal_report(gold, logits, fit_temperature=False)


def test_overconfident_teacher_gets_a_temperature_above_one():
    # 90% accurate but ~99.99% confident -> NLL is minimised by flattening (T > 1)
    gold = ["present"] * 9 + ["absent"]
    logits = [[10.0, 0.0, 0.0]] * 10
    assert signal_report(gold, logits)["calibration_temperature"]["t"] > 1.0


def test_two_half_split_fits_on_one_half_and_scores_the_other():
    gold = ["present"] * 9 + ["absent"]
    logits = [[10.0, 0.0, 0.0]] * 10
    docs = [f"d{i // 2}" for i in range(10)]          # 5 documents, 2 examples each
    r = signal_report(gold, logits, doc_ids=docs)["calibration_temperature"]
    a, b = r["two_half_document_split"]
    assert (a["fit_on"], a["scored_on"]) == ("A", "B")
    assert (b["fit_on"], b["scored_on"]) == ("B", "A")
    assert a["n_fit"] + a["n_scored"] == 10 and a["n_fit"] == b["n_scored"]
    assert a["n_fit"] % 2 == 0                         # whole documents, never split
    assert "two_half_document_split" not in signal_report(gold, logits)["calibration_temperature"]


# ------------------------------------------------------------------ student runs


def _data_dir(tmp_path):
    import json
    rows = []
    for split, n in (("train", 24), ("dev", 8)):
        for x in _examples(n):
            rows.append({**x, "id": f"{split}-{x['id']}", "split": split, "in_scope": True})
    rows.append({**rows[0], "id": "test-x0", "split": "test"})  # must never be read
    (tmp_path / "maccrobat_context.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def _teacher_dir(tmp_path, ids, drop=0):
    import json
    d = tmp_path / "teacher"
    d.mkdir()
    for name in ("teacher_insample_train.jsonl", "teacher_oof_train.jsonl"):
        (d / name).write_text("".join(json.dumps({"id": i, "logits": [1.0, 0.0, -1.0]}) + "\n"
                                      for i in ids[drop:]))
    return d


def test_train_students_writes_results_and_resumes(tok, tmp_path):
    import json

    from clinical_insights.context.distill import train_students
    data = _data_dir(tmp_path)
    train_ids = [f"train-x{i}" for i in range(24)]
    built = []

    def make_model(vocab_size):
        built.append(vocab_size)
        return _tiny(tok, layers=2)

    kw = dict(student="tiny", keep_layers=None, arms=["gold", "oof"], seeds=[0],
              teacher_dir=_teacher_dir(tmp_path, train_ids), temperature=2.0, alpha=0.5,
              epochs=2, tag="t", lr=5e-3, batch_size=8, max_length=32,
              make_model=make_model, make_tokenizer=lambda: tok, device=torch.device("cpu"))
    res = train_students(data, tmp_path / "out", **kw)
    assert [r["arm"] for r in res] == ["gold", "oof"]
    assert [r["alpha"] for r in res] == [0.0, 0.5]  # gold arm never uses the teacher
    saved = json.loads((tmp_path / "out/distill/t/oof_seed0.json").read_text())
    assert saved["select"] == "best_dev" and saved["params"] > 0 and len(saved["history"]) == 2
    preds = (tmp_path / "out/distill/t/predictions/gold_seed0.jsonl").read_text().splitlines()
    assert len(preds) == 8
    train_students(data, tmp_path / "out", **kw)  # rerun: both runs already done
    assert len(built) == 2


def test_train_students_saves_a_loadable_model_without_the_pooler(tok, tmp_path):
    import json

    from clinical_insights.context.distill import train_students
    from clinical_insights.context.train import load_split
    data = _data_dir(tmp_path)

    def make_model(vocab_size):
        torch.manual_seed(0)
        enc = BertModel(BertConfig(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, intermediate_size=64,
                                   max_position_embeddings=64))  # with a pooler
        return MarkerClassifier(enc)

    (res,) = train_students(data, tmp_path / "out", student="tiny", keep_layers=None,
                            arms=["gold"], seeds=[0], teacher_dir=tmp_path, temperature=2.0,
                            alpha=0.5, epochs=2, tag="t", lr=5e-3, batch_size=8,
                            max_length=32, make_model=make_model, make_tokenizer=lambda: tok,
                            device=torch.device("cpu"), save_model=True)
    folder = tmp_path / "out/distill/t/model/gold_seed0"
    config = json.loads((folder / "config.json").read_text())
    assert config["kept_epoch"] == res["kept_epoch"] and config["distillation"]["arm"] == "gold"
    clf = ContextClassifier.load(folder, device="cpu")
    assert clf.model.encoder.pooler is None
    pooler = sum(p.numel() for p in make_model(len(tok)).encoder.pooler.parameters())
    assert res["params"] == sum(p.numel() for p in clf.model.parameters()) + pooler
    dev = load_split(data, "dev")
    saved = [json.loads(line)["pred"] for line in
             (tmp_path / "out/distill/t/predictions/gold_seed0.jsonl").read_text().splitlines()]
    assert [r["label"] for r in clf.predict(dev)] == saved  # the kept epoch was saved


def test_train_students_refuses_incomplete_teacher_logits(tok, tmp_path):
    from clinical_insights.context.distill import train_students
    data = _data_dir(tmp_path)
    with pytest.raises(ValueError, match="no logits"):
        train_students(data, tmp_path / "out", student="tiny", keep_layers=None,
                       arms=["insample"], seeds=[0],
                       teacher_dir=_teacher_dir(tmp_path, [f"train-x{i}" for i in range(24)],
                                                drop=1),
                       temperature=2.0, alpha=0.5, epochs=1, tag="t",
                       make_model=lambda v: _tiny(tok, layers=2), make_tokenizer=lambda: tok,
                       device=torch.device("cpu"))


def test_merged_teacher_unions_folds_and_flat_files_round_trip(tmp_path):
    import json

    from clinical_insights.context.distill import merged_teacher, write_teacher_files
    d = tmp_path / "step0"
    d.mkdir()
    (d / "folds.json").write_text(json.dumps({"k": 2}))
    (d / "fold0_oof.jsonl").write_text('{"id": "a", "logits": [1, 0, 0]}\n')
    (d / "fold1_oof.jsonl").write_text('{"id": "b", "logits": [0, 1, 0]}\n')
    (d / "insample_train.jsonl").write_text('{"id": "a", "logits": [2, 0, 0]}\n'
                                            '{"id": "b", "logits": [0, 2, 0]}\n')
    assert merged_teacher(d, "oof") == {"a": [1, 0, 0], "b": [0, 1, 0]}
    write_teacher_files(d, tmp_path / "flat")
    oof = (tmp_path / "flat/teacher_oof_train.jsonl").read_text().splitlines()
    assert [json.loads(r)["id"] for r in oof] == ["a", "b"]
    (d / "fold1_oof.jsonl").write_text('{"id": "a", "logits": [0, 1, 0]}\n')
    with pytest.raises(ValueError, match="repeats"):
        merged_teacher(d, "oof")
