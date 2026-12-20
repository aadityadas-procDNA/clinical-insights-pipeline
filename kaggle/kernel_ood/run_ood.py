"""Kaggle entry point: PubMedBERT predictions on the out-of-domain sets (GPU).

Only the model runs here; the rule baselines are cheap and run locally
(clinical_insights.context.evaluate_ood reads these predictions from its cache).

Inputs:
  private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py):
    clinical_insights_pipeline-*.whl, ood_bioscope.jsonl (CC BY 2.0), BUILD_INFO.json
  NegEx evaluation file, downloaded here from its public GitHub source and checked
  against the SHA-256 in data/manifest.json. It has no licence, so it is never
  re-hosted in the dataset and only ids + predictions leave this job.
  The published model from the Hugging Face Hub at the pinned revision.
Outputs (/kaggle/working): predictions/ood_{negex,bioscope}_pubmedbert.jsonl (id, pred),
BUILD_INFO.json, env.json
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request

NEGEX_URL = "https://raw.githubusercontent.com/chapmanbe/negex/master/rsAnnotations-1-120-random.txt"
NEGEX_SHA256 = "63763b4dcd97e7874dd3162b8a87103f8205bbe1a0f1f64669ad3f29e97b53c8"
OUT = "/kaggle/working"

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/ood_bioscope.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), os.path.join(OUT, "BUILD_INFO.json"))
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
# --no-deps: only clinical_insights.context.model (torch + transformers, both in the
# image) and the stdlib-only NegEx parser are imported; medspaCy is not needed.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])

import csv  # noqa: E402
import io  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402

from clinical_insights.context import HUB_MODEL, HUB_REVISION  # noqa: E402
from clinical_insights.context.model import ContextClassifier  # noqa: E402
from clinical_insights.data.ood import negex_examples  # noqa: E402

req = urllib.request.Request(NEGEX_URL, headers={"User-Agent": "clinical-insights-pipeline"})
raw = urllib.request.urlopen(req, timeout=120).read()
if hashlib.sha256(raw).hexdigest() != NEGEX_SHA256:
    raise SystemExit("NegEx file differs from the checksum in data/manifest.json")
rows = list(csv.reader(io.StringIO(raw.decode("utf-8", errors="replace"), newline=""),
                       delimiter="\t"))
negex, dropped = negex_examples(rows)
with open(os.path.join(data_dir, "ood_bioscope.jsonl"), encoding="utf-8") as f:
    bioscope = [json.loads(line) for line in f]
print(f"negex {len(negex)} (dropped {dropped}), bioscope {len(bioscope)}", flush=True)

clf = ContextClassifier.load(HUB_MODEL, revision=HUB_REVISION)
os.makedirs(os.path.join(OUT, "predictions"), exist_ok=True)
for name, xs in (("negex", negex), ("bioscope", bioscope)):
    preds = clf.predict(xs, batch_size=64)
    path = os.path.join(OUT, "predictions", f"ood_{name}_pubmedbert.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for x, p in zip(xs, preds, strict=True):
            f.write(json.dumps({"id": x["id"], "pred": p["label"]}) + "\n")
    print(f"{name}: {len(xs)} predictions -> {path}", flush=True)

env = {"torch": torch.__version__, "transformers": transformers.__version__,
       "python": sys.version.split()[0], "device": str(clf.device),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "model": f"{HUB_MODEL}@{HUB_REVISION}"}
with open(os.path.join(OUT, "env.json"), "w") as f:
    json.dump(env, f, indent=1)
print(json.dumps(env), flush=True)
