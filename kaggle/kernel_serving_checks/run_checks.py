"""Kaggle entry point, phase 6 checks after step 2 (docs/serving_plan.md, "Step 2 checks").

Everything on one CPU-only machine, so the numbers compare with each other:
  0. Install the project wheel and the serving packages (exact versions as uv.lock).
     Smoke: each check on 8 examples, so a bug fails in minutes.
  1. Experiment E's own benchmark (context.bench speed), teacher and 6-layer architectures:
     is batch 32 slow on this machine even for the bare model?
  2. One call broken down (serve.bench_checks path), teacher and student: forward only,
     tokenising only, full predict on the main thread and from a worker thread.
  3. Step 2's HTTP benchmark again (serve.bench_http run), so the HTTP cost compares with
     check 2 on the same machine.
  4. Workers under concurrent load (serve.bench_checks load): 1 worker x 4 threads vs
     2 workers x 2 threads, 1 and 4 clients, one item per request.

The servers listen on 127.0.0.1 inside the kernel; no port is opened to the internet. Both
models are public: no secrets. The test split is not read.

Inputs: private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py)
Outputs (/kaggle/working/checks): speed.json, path_<model>.json, http.json, load.json, logs
"""
import glob
import json
import os
import shutil
import subprocess
import sys

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
OUT = "/kaggle/working"
CHECKS = f"{OUT}/checks"
THREADS = str(min(4, os.cpu_count() or 1))
N, REPEATS = "256", "5"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), f"{OUT}/BUILD_INFO.json")
with open(os.path.join(data_dir, "BUILD_INFO.json")) as f:
    os.environ["GIT_COMMIT"] = json.load(f)["git_commit"]
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "fastapi==0.168.3", "uvicorn==0.58.0", "httpx==0.29.0"])
os.makedirs(CHECKS, exist_ok=True)
checks = [sys.executable, "-m", "clinical_insights.serve.bench_checks"]
common = ["--data", data_dir]


def run(*args):
    print(">>", " ".join(args[2:]), flush=True)
    subprocess.check_call(list(args))


# 0. smoke
run(*checks, "path", "--model", "student", *common, "--out", "/kaggle/tmp/smoke/path.json",
    "--threads", THREADS, "--n", "8", "--repeats", "1")
run(*checks, "load", "--models", "student", *common, "--out", "/kaggle/tmp/smoke/load.json",
    "--n", "8", "--repeats", "1")

# 1. experiment E's benchmark, on this machine
run(sys.executable, "-m", "clinical_insights.context.bench", "speed", *common,
    "--out", f"{CHECKS}/speed.json", "--archs", "teacher,pubmedbert6l",
    "--threads", THREADS, "--n", N, "--repeats", REPEATS)

# 2. one call broken down
for model in ("teacher", "student"):
    run(*checks, "path", "--model", model, *common, "--out", f"{CHECKS}/path_{model}.json",
        "--threads", THREADS, "--n", N, "--repeats", REPEATS)

# 3. step 2's HTTP benchmark, on this machine
run(sys.executable, "-m", "clinical_insights.serve.bench_http", "run", *common,
    "--out", f"{CHECKS}/http.json", "--models", "teacher,student", "--threads", THREADS,
    "--n", N, "--repeats", REPEATS)

# 4. workers under concurrent load (3 passes per setting: 4 settings per model)
run(*checks, "load", "--models", "teacher,student", *common, "--out", f"{CHECKS}/load.json",
    "--n", N, "--repeats", "3")
