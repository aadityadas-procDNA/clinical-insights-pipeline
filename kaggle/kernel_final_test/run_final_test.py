"""Kaggle entry point: the distillation final test (docs/distillation_plan.md,
"Final test plan"). Run once.

On CPU, 4 threads: the teacher (Hub, pinned revision) and the final student from
experiment E, each fp32 and int8, predict
  1. dev, compared with E's dev predictions (integrity check: if fp32 changes more than
     2 dev labels the job stops before test is read);
  2. MACCROBAT test (in scope) and NegEx.
Only ids, labels and logits leave the job. Scoring happens locally against the
committed plan: clinical_insights.context.distill_final.

The GPU machine is requested only so the CPU matches the one E's int8 check ran on;
the GPU itself is hidden. No secrets, so this runs straight from a CLI push.

Inputs:
  private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py):
    clinical_insights_pipeline-*.whl, maccrobat_context.jsonl (CC BY 4.0), BUILD_INFO.json
  output of kernel aadityavardhan/clinical-insights-distill-final (experiment E):
    distill/E/pubmedbert6l_final/model/insample_seed0/, distill/E/int8_*_dev_predictions.jsonl
  NegEx evaluation file from its public GitHub source, checked against the SHA-256 in
    data/manifest.json. It has no licence, so it is never re-hosted.
Outputs (/kaggle/working): predictions/{dev,test,negex}_{teacher,student}_{fp32,int8}.jsonl
(id, pred, logits), checks.json, env.json, BUILD_INFO.json, BUILD_INFO_E.json
"""
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request

NEGEX_URL = "https://raw.githubusercontent.com/chapmanbe/negex/master/rsAnnotations-1-120-random.txt"
NEGEX_SHA256 = "63763b4dcd97e7874dd3162b8a87103f8205bbe1a0f1f64669ad3f29e97b53c8"
TEACHER = "intrinsicvardhan/clinical-context-pubmedbert"
TEACHER_REVISION = "2b1879d193b688d0ea8013bb6ea04de99a8cf789"
MAX_DEV_LABEL_CHANGES = 2  # fp32 only; fixed in the plan before the run
THREADS = min(4, os.cpu_count() or 1)
OUT = "/kaggle/working"
PRED = f"{OUT}/predictions"

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, like E's int8 check
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
e_dir = os.path.dirname(glob.glob("/kaggle/input/**/distill/E/int8_student.json",
                                  recursive=True)[0])
student_dir = os.path.join(e_dir, "pubmedbert6l_final", "model", "insample_seed0")
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), f"{OUT}/BUILD_INFO.json")
shutil.copy(os.path.join(e_dir, "..", "..", "BUILD_INFO.json"), f"{OUT}/BUILD_INFO_E.json")
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])

import torch  # noqa: E402

from clinical_insights.context import LABELS  # noqa: E402
from clinical_insights.context.bench import environment, quantize_int8  # noqa: E402
from clinical_insights.context.distill import logits_for  # noqa: E402
from clinical_insights.context.model import ContextClassifier  # noqa: E402
from clinical_insights.data.ood import negex_examples  # noqa: E402

torch.set_num_threads(THREADS)
CPU = torch.device("cpu")

with open(os.path.join(data_dir, "maccrobat_context.jsonl"), encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]
dev = [x for x in rows if x["split"] == "dev" and x["in_scope"]]
os.makedirs(PRED, exist_ok=True)


def write(path, xs, logits):
    with open(path, "w", encoding="utf-8") as f:
        for x, lg in zip(xs, logits, strict=True):
            pred = LABELS[max(range(len(LABELS)), key=lg.__getitem__)]
            f.write(json.dumps({"id": x["id"], "pred": pred, "logits": lg}) + "\n")


# 1. Load the four models and check them on dev against experiment E.
models, checks = {}, {}
for name, source, revision, e_stem in (("teacher", TEACHER, TEACHER_REVISION, "int8_teacher"),
                                       ("student", student_dir, None, "int8_student")):
    clf = ContextClassifier.load(source, revision=revision, device="cpu")
    for prec, model in (("fp32", clf.model), ("int8", quantize_int8(clf.model))):
        key = f"{name}_{prec}"
        models[key] = (model, clf.tokenizer, clf.max_length)
        logits = logits_for(model, clf.tokenizer, dev, clf.max_length, CPU)
        write(f"{PRED}/dev_{key}.jsonl", dev, logits)
        preds = [LABELS[max(range(len(LABELS)), key=lg.__getitem__)] for lg in logits]
        with open(f"{e_dir}/{e_stem}_{prec}_dev_predictions.jsonl") as f:
            ref = {r["id"]: r for r in map(json.loads, f)}
        changed = sum(p != ref[x["id"]]["pred"] for x, p in zip(dev, preds, strict=True))
        max_diff = max(abs(a - b) for x, lg in zip(dev, logits, strict=True)
                       for a, b in zip(lg, ref[x["id"]]["logits"], strict=True))
        checks[key] = {"dev_n": len(dev), "dev_labels_changed_vs_E": changed,
                       "max_abs_logit_diff_vs_E": max_diff}
        print(f"check {key}: {changed} dev labels differ from E, max |logit diff| "
              f"{max_diff:.2e}", flush=True)
        if prec == "fp32" and changed > MAX_DEV_LABEL_CHANGES:
            raise SystemExit(f"{key} does not reproduce E on dev ({changed} labels differ); "
                             "stopping before the test split is read")
with open(f"{OUT}/checks.json", "w") as f:
    json.dump(checks, f, indent=1)

# 2. Only now read test and NegEx.
test = [x for x in rows if x["split"] == "test" and x["in_scope"]]
req = urllib.request.Request(NEGEX_URL, headers={"User-Agent": "clinical-insights-pipeline"})
raw = urllib.request.urlopen(req, timeout=120).read()
if hashlib.sha256(raw).hexdigest() != NEGEX_SHA256:
    raise SystemExit("NegEx file differs from the checksum in data/manifest.json")
negex, dropped = negex_examples(list(csv.reader(
    io.StringIO(raw.decode("utf-8", errors="replace"), newline=""), delimiter="\t")))
print(f"dev {len(dev)}, test {len(test)} ({len({x['doc_id'] for x in test})} documents), "
      f"negex {len(negex)} (dropped {dropped})", flush=True)

for split, xs in (("test", test), ("negex", negex)):
    for key, (model, tok, max_len) in models.items():
        write(f"{PRED}/{split}_{key}.jsonl", xs, logits_for(model, tok, xs, max_len, CPU))
        print(f"{split} {key}: {len(xs)} predictions", flush=True)

with open(f"{OUT}/env.json", "w") as f:
    json.dump({**environment(THREADS), "teacher": f"{TEACHER}@{TEACHER_REVISION}",
               "student": "distill/E/pubmedbert6l_final/model/insample_seed0"}, f, indent=1)
print("done", flush=True)
