"""Kaggle entry point, phase 6 step 2 (docs/serving_plan.md): the API measured through HTTP.

  1. Install the project wheel and the serving packages (the same exact versions as uv.lock).
  2. Smoke: the student, 8 examples, 1 repeat, so a bug fails in a few minutes.
  3. Teacher and student, 256 dev examples, batch 1 and 32, warm-up 1, median of 5 passes:
     HTTP vs direct engine calls, startup time, server memory, label check.

CPU-only kernel (no GPU quota). The server runs inside the kernel on 127.0.0.1; no port is
opened to the internet. Both models are public, so no secrets: runs from a CLI push.
The test split is not read.

Inputs: private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py):
  clinical_insights_pipeline-*.whl, maccrobat_context.jsonl (CC BY 4.0), BUILD_INFO.json
Outputs (/kaggle/working): serving/http.json, serving/server_<model>.log, BUILD_INFO.json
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
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "fastapi==0.168.3", "uvicorn==0.58.0", "httpx==0.29.0"])
bench = [sys.executable, "-m", "clinical_insights.serve.bench_http", "run", "--data", data_dir,
         "--threads", THREADS]

# 2. smoke
subprocess.check_call([*bench, "--out", "/kaggle/tmp/smoke/http.json", "--models", "student",
                       "--n", "8", "--repeats", "1"])

# 3. the measurement
subprocess.check_call([*bench, "--out", f"{OUT}/serving/http.json", "--models", "teacher,student",
                       "--n", "256", "--repeats", "5"])
