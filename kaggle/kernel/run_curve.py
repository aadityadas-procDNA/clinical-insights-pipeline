"""Kaggle entry point: install the package wheel from the private dataset,
then run the learning curve on one GPU.

Inputs (private Kaggle dataset aadityavardhan/clinical-insights-context):
  clinical_insights_pipeline-*.whl   the package, built from the commit in BUILD_INFO.json
  maccrobat_context.jsonl            the processed examples (CC BY 4.0, MACCROBAT2020)
  BUILD_INFO.json                    git commit the wheel and data were built from
Outputs (/kaggle/working): curve/*.json, predictions/*.jsonl, model/, BUILD_INFO.json
"""
import glob
import os
import shutil
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # T4 x2: use one GPU, no DataParallel
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_file = glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0]
data_dir = os.path.dirname(data_file)
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), "/kaggle/working/BUILD_INFO.json")

# --no-deps: training needs only torch + transformers, which the Kaggle image
# provides (versions are recorded in every result file). The package pins
# Python 3.12 for scispaCy; the training code runs on the image's Python.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])
subprocess.check_call([sys.executable, "-m", "clinical_insights.context.train",
                       "--data", data_dir, "--out", "/kaggle/working", "--save-model"])
