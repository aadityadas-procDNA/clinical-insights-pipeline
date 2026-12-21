"""Kaggle entry point, distillation experiment E (docs/distillation_plan.md).

  1. Smoke: one tiny speed measurement, so a bug fails in a minute.
  2. The final student (GPU): PubMedBERT-6L, in-sample signal, T = 2, alpha = 0.9,
     8 epochs, best dev epoch, seed 0 (fixed before the run), weights saved.
  3. int8 check (CPU): dev accuracy fp32 vs int8, for that student and for the
     published teacher (Hub, pinned revision).
  4. Speed (CPU, after training has finished): teacher and the three students,
     fp32 and int8, random weights (speed depends on the architecture only).

No secrets are needed, so this kernel runs straight from a CLI push. The test split
is not read.

Inputs: private dataset aadityavardhan/clinical-insights-context (kaggle/build_dataset.py):
  clinical_insights_pipeline-*.whl, maccrobat_context.jsonl (CC BY 4.0), BUILD_INFO.json,
  teacher_insample_train.jsonl
Outputs (/kaggle/working/distill/E): pubmedbert6l_final/ (result, dev predictions,
model/insample_seed0/ weights), int8_student.json, int8_teacher.json (+ predictions),
speed.json; BUILD_INFO.json
"""
import glob
import json
import os
import shutil
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
OUT = "/kaggle/working"
E = f"{OUT}/distill/E"
THREADS = str(min(4, os.cpu_count() or 1))
TEACHER = "intrinsicvardhan/clinical-context-pubmedbert"
TEACHER_REVISION = "2b1879d193b688d0ea8013bb6ea04de99a8cf789"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), f"{OUT}/BUILD_INFO.json")
with open(os.path.join(data_dir, "BUILD_INFO.json")) as f:
    os.environ["GIT_COMMIT"] = json.load(f)["git_commit"]
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])
bench = [sys.executable, "-m", "clinical_insights.context.bench"]

# 1. smoke
subprocess.check_call([*bench, "speed", "--data", data_dir, "--out", "/kaggle/tmp/smoke.json",
                       "--archs", "minilm", "--n", "8", "--repeats", "1", "--threads", THREADS])

# 2. final student
subprocess.check_call([sys.executable, "-m", "clinical_insights.context.distill",
                       "train-student", "--data", data_dir, "--out", OUT,
                       "--teacher-dir", data_dir,
                       "--student", "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
                       "--keep-layers", "0,2,4,6,8,10", "--arms", "insample", "--seeds", "0",
                       "--temperature", "2", "--alpha", "0.9", "--epochs", "8", "--lr", "3e-5",
                       "--tag", "E/pubmedbert6l_final", "--save-model"])

# 3. int8 accuracy on dev (CPU)
subprocess.check_call([*bench, "int8-check", "--data", data_dir, "--threads", THREADS,
                       "--model", f"{E}/pubmedbert6l_final/model/insample_seed0",
                       "--out", f"{E}/int8_student.json"])
subprocess.check_call([*bench, "int8-check", "--data", data_dir, "--threads", THREADS,
                       "--model", TEACHER, "--revision", TEACHER_REVISION,
                       "--out", f"{E}/int8_teacher.json"])

# 4. speed (CPU)
subprocess.check_call([*bench, "speed", "--data", data_dir, "--out", f"{E}/speed.json",
                       "--threads", THREADS])
