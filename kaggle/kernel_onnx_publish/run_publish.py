"""Kaggle entry point, phase 6: the ONNX folders that get published to the Hub.

For the teacher and the student (serve/onnx_export.py prepare): export from the Hub at the
pinned PyTorch commit, verify on all 1,748 dev examples (<= 2 labels changed, from the files
on disk), write verification.json next to the model. A model that fails is not written out
as publishable (the command raises). Uploading happens afterwards, from the owner's machine.

CPU-only kernel. Both models are public: no secrets. The test split is not read.

Inputs: private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py)
Outputs (/kaggle/working/publish/<name>/): model.onnx, model.onnx.data, config.json,
onnx.json, verification.json, tokenizer files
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
subprocess.check_call([sys.executable, "-m", "clinical_insights.serve.onnx_export", "prepare",
                       "--data", data_dir, "--threads", THREADS, "--models", "teacher,student",
                       "--out", f"{OUT}/publish"])
