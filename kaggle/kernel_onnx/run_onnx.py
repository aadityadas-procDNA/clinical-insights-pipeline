"""Kaggle entry point, phase 6 step 3 (docs/serving_plan.md, "ONNX Runtime experiment").

  0. Install the project wheel, ONNX Runtime and the exporter packages (exact versions as
     uv.lock). Smoke: the student exported, verified and timed on a few examples.
  1. For the teacher and the student: export to ONNX, verify on all 1,748 dev examples
     (<= 2 labels changed), time PyTorch vs ONNX Runtime side by side at batch sizes 1 to 32,
     memory of each engine alone; then the plan's decision rule.

CPU-only kernel, like step 2. Both models are public: no secrets. The test split is not read.

Inputs: private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py)
Outputs (/kaggle/working/onnx): onnx.json (results), models/<name>/ (the exported folders)
"""
import glob
import json
import os
import shutil
import subprocess
import sys

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
OUT = "/kaggle/working"
THREADS = str(min(4, os.cpu_count() or 1))

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), f"{OUT}/BUILD_INFO.json")
with open(os.path.join(data_dir, "BUILD_INFO.json")) as f:
    os.environ["GIT_COMMIT"] = json.load(f)["git_commit"]
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime==1.32.0",
                       "onnx==1.23.2", "onnxscript==0.7.2"])
onnx = [sys.executable, "-m", "clinical_insights.serve.onnx_export", "run", "--data", data_dir,
        "--threads", THREADS]

# 0. smoke (dev verification still runs on all 1,748 examples: the student takes minutes)
subprocess.check_call([*onnx, "--out", "/kaggle/tmp/smoke", "--models", "student",
                       "--n", "8", "--repeats", "1"])

# 1. the experiment
subprocess.check_call([*onnx, "--out", f"{OUT}/onnx", "--models", "teacher,student",
                       "--n", "256", "--repeats", "5"])
