"""Kaggle entry point: distillation students, logged live to W&B.

Inputs (private dataset aadityavardhan/clinical-insights-context, kaggle/build_dataset.py):
  clinical_insights_pipeline-*.whl, maccrobat_context.jsonl (CC BY 4.0), BUILD_INFO.json,
  teacher_{insample,oof}_train.jsonl (step-0 teacher logits)
Secret (notebook editor -> Add-ons -> Secrets, attached to this notebook):
  WANDB_API_KEY. Kaggle secrets do not reach CLI-pushed versions, so start the run
  from the editor (Save Version -> Save & Run All).
Outputs (/kaggle/working): distill/<tag>/*.json, distill/<tag>/predictions/*.jsonl,
BUILD_INFO.json
"""
import glob
import json
import os
import shutil
import subprocess
import sys

# What this job runs. Edit here; the kernel file is pushed as is.
# Experiment A (done, results/distill/A_pubmedbert6l) ran one call: arms gold,insample,oof,
# T = 2, alpha = 0.5, 6 epochs, tag A_pubmedbert6l.
# Experiment B: temperature x alpha for the in-sample signal, PubMedBERT-6L, 8 epochs,
# 3 seeds each, plus gold-only at 8 epochs. One train-student call per setting.
COMMON = ["--student", "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
          "--keep-layers", "0,2,4,6,8,10", "--seeds", "0,1,2", "--epochs", "8"]
RUNS = [["--arms", "gold", "--tag", "B/gold"]] + [
    ["--arms", "insample", "--temperature", str(t), "--alpha", str(a), "--tag", f"B/T{t}_a{a}"]
    for t in (1, 2, 4) for a in (0.5, 0.9)]
WANDB = {"project": "clinical-insights-pipeline", "entity": "intrinsicvar-thapar-university",
         "base_url": "https://api.forge.coreweave.com"}
REQUIRE_WANDB = True  # fail in seconds, not after a full run, if the secret is not attached

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), "/kaggle/working/BUILD_INFO.json")
with open(os.path.join(data_dir, "BUILD_INFO.json")) as f:
    os.environ["GIT_COMMIT"] = json.load(f)["git_commit"]
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]

wandb_args = []
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception as e:  # not attached, or a CLI-pushed version
    if REQUIRE_WANDB:
        raise SystemExit(f"W&B secret unavailable ({type(e).__name__}): attach WANDB_API_KEY "
                         "in the notebook editor (Add-ons -> Secrets) and run from there"
                         ) from None
    print("W&B secret unavailable; training without live logging", flush=True)
else:
    os.environ["WANDB_BASE_URL"] = WANDB["base_url"]
    os.environ["WANDB_SILENT"] = "true"
    wandb_args = ["--wandb-project", WANDB["project"], "--wandb-entity", WANDB["entity"]]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wandb==0.32.0"])

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])
for run in RUNS:
    subprocess.check_call([sys.executable, "-m", "clinical_insights.context.distill",
                           "train-student", "--data", data_dir, "--out", "/kaggle/working",
                           "--teacher-dir", data_dir, *COMMON, *run, *wandb_args])
