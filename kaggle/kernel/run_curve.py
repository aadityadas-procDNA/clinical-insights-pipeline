"""Kaggle entry point: install the package wheel from the private dataset,
then run the learning curve on one GPU, logging each run live to W&B.

Inputs (private Kaggle dataset aadityavardhan/clinical-insights-context, built by
kaggle/build_dataset.py):
  clinical_insights_pipeline-*.whl   the package, built from the commit in BUILD_INFO.json
  maccrobat_context.jsonl            the processed examples (CC BY 4.0, MACCROBAT2020)
  BUILD_INFO.json                    git commit the wheel and data were built from
Secret (Kaggle notebook editor -> Add-ons -> Secrets, attached to this notebook):
  WANDB_API_KEY                      W&B key; never stored in the dataset or the code
Outputs (/kaggle/working): curve/*.json, predictions/*.jsonl, model/ (with --save-model),
BUILD_INFO.json
"""
import glob
import json
import os
import shutil
import subprocess
import sys

# What this job runs. Edit here; the kernel file is pushed as is.
# Current job: rerun the small sizes with no early stopping (patience 0); every
# run trains all planned epochs and keeps the best dev epoch.
TRAIN_ARGS = ["--sizes", "50,100,200,500", "--patience", "0"]
WANDB = {"project": "clinical-insights-pipeline", "entity": "intrinsicvar-thapar-university",
         "base_url": "https://api.forge.coreweave.com"}
REQUIRE_WANDB = True  # fail in seconds, not after a full run, if the secret is not attached

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # T4 x2: use one GPU, no DataParallel
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_file = glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0]
data_dir = os.path.dirname(data_file)
wheel = glob.glob(os.path.join(data_dir, "*.whl"))[0]
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), "/kaggle/working/BUILD_INFO.json")
with open(os.path.join(data_dir, "BUILD_INFO.json")) as f:
    os.environ["GIT_COMMIT"] = json.load(f)["git_commit"]

wandb_args = []
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception as e:  # not attached, or not running on Kaggle
    if REQUIRE_WANDB:
        raise SystemExit(f"W&B secret unavailable ({type(e).__name__}): attach WANDB_API_KEY "
                         "in the notebook editor (Add-ons -> Secrets), or set REQUIRE_WANDB"
                         ) from None
    print("W&B secret unavailable; training without live logging", flush=True)
else:
    os.environ["WANDB_BASE_URL"] = WANDB["base_url"]
    os.environ["WANDB_SILENT"] = "true"
    wandb_args = ["--wandb-project", WANDB["project"], "--wandb-entity", WANDB["entity"]]
    # The image's wandb may predate APIs train.py uses; pin the tested version.
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wandb==0.32.0"])

# --no-deps: training needs only torch + transformers (+ wandb), which the Kaggle
# image provides (versions are recorded in every result file). The package pins
# Python 3.12 for scispaCy; the training code runs on the image's Python.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                       "--ignore-requires-python", wheel])
subprocess.check_call([sys.executable, "-m", "clinical_insights.context.train",
                       "--data", data_dir, "--out", "/kaggle/working",
                       *TRAIN_ARGS, *wandb_args])
