"""Kaggle entry point, distillation step 0: teacher logits on the training split.

  1. in-sample: the published teacher (Hub, pinned revision) on train and dev
  2. out-of-fold: 5 fold teachers, each trained on 4/5 of the training documents with
     the published recipe, each labelling only the fold it never saw (+ dev)

No secrets are needed, so this kernel can be pushed and run from the CLI.
A 200-example smoke run goes first (into /kaggle/tmp) so a bug fails in about a
minute instead of after the full job.

Inputs: private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py):
  clinical_insights_pipeline-*.whl, maccrobat_context.jsonl (CC BY 4.0), BUILD_INFO.json
Outputs (/kaggle/working): teacher/ (logits as id + 3 floats, folds.json, fold*.json),
BUILD_INFO.json
"""
import glob
import os
import shutil
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # T4 x2: one GPU
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), "/kaggle/working/BUILD_INFO.json")
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
# --no-deps: torch + transformers + huggingface_hub come with the image.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])

run = [sys.executable, "-m", "clinical_insights.context.distill", "teacher-signal",
       "--data", data_dir]
subprocess.check_call([*run, "--out", "/kaggle/tmp/smoke", "--limit", "200"])
shutil.rmtree("/kaggle/tmp/smoke")
subprocess.check_call([*run, "--out", "/kaggle/working"])
