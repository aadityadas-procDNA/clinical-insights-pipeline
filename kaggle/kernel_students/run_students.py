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
import statistics
import subprocess
import sys

# What this job runs. Edit here; the kernel file is pushed as is.
# Experiment A (done, results/distill/A_pubmedbert6l): arms gold,insample,oof, T = 2,
# alpha = 0.5, 6 epochs.
# Experiment B (done, results/distill/B): in-sample, T x alpha, 8 epochs; selected T = 2,
# alpha = 0.9.
# Experiment C: two smaller students, gold-only vs distilled (T = 2, alpha = 0.9),
# 8 epochs, seeds 0-2. PubMedBERT-6L is not rerun: B's gold and T2_a0.9 runs are its arms.
# Each small student first gets a learning-rate check on gold-only training with seeds
# 7 and 8 (not the main seeds, and not distilled, so the choice favours neither arm).
STUDENTS = {"minilm": "nreimers/MiniLM-L6-H384-uncased", "tinybiobert": "nlpie/tiny-biobert"}
LRS = ("3e-05", "1e-04", "3e-04")
LR_SEEDS = "7,8"
MAIN_SEEDS = "0,1,2"
EPOCHS = "8"
DISTILL = ["--temperature", "2", "--alpha", "0.9"]
WANDB = {"project": "clinical-insights-pipeline", "entity": "intrinsicvar-thapar-university",
         "base_url": "https://api.forge.coreweave.com"}
REQUIRE_WANDB = True  # fail in seconds, not after a full run, if the secret is not attached
OUT = "/kaggle/working"

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

data_dir = os.path.dirname(glob.glob("/kaggle/input/**/maccrobat_context.jsonl", recursive=True)[0])
shutil.copy(os.path.join(data_dir, "BUILD_INFO.json"), f"{OUT}/BUILD_INFO.json")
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

# Preflight (about a minute): every student loads, the markers are single tokens that
# survive encoding, and a forward pass gives 3 logits. Fails before any training.
PREFLIGHT = r"""
import sys, torch
from transformers import AutoTokenizer
from clinical_insights.context.distill import build_student, n_params
from clinical_insights.context.inputs import E_END, E_START, encode
name = sys.argv[1]
tok = AutoTokenizer.from_pretrained(name)
tok.add_special_tokens({"additional_special_tokens": [E_START, E_END]})
for m in (E_START, E_END):
    assert tok.tokenize(f"a {m} b") == [*tok.tokenize("a"), m, *tok.tokenize("b")], m
text = "Biopsy showed no Malignant cells."
start = text.index("Malignant")
enc = encode(tok, text, start, start + len("Malignant"), 192)
assert enc["input_ids"][enc["e_index"]] == tok.convert_tokens_to_ids(E_START)
lower = tok("A")["input_ids"] == tok("a")["input_ids"]
model = build_student(name, len(tok)).eval()
with torch.no_grad():
    out = model(torch.tensor([enc["input_ids"]]), torch.tensor([enc["attention_mask"]]),
                torch.tensor([enc["e_index"]]))
assert out.shape == (1, 3)
cfg = model.encoder.config
print(f"preflight ok: {name}: {n_params(model):,} params, {cfg.num_hidden_layers} layers, "
      f"hidden {cfg.hidden_size}, vocab {len(tok)}, lowercase={lower}, "
      f"tokens={tok.convert_ids_to_tokens(enc['input_ids'])}", flush=True)
"""
for hub_id in STUDENTS.values():
    subprocess.check_call([sys.executable, "-c", PREFLIGHT, hub_id])


def train(hub_id, *args):
    subprocess.check_call([sys.executable, "-m", "clinical_insights.context.distill",
                           "train-student", "--data", data_dir, "--out", OUT,
                           "--teacher-dir", data_dir, "--student", hub_id, "--epochs", EPOCHS,
                           *args, *wandb_args])


for key, hub_id in STUDENTS.items():
    means = {}
    for lr in LRS:
        tag = f"C/{key}/lrcheck_{lr}"
        train(hub_id, "--arms", "gold", "--seeds", LR_SEEDS, "--lr", lr, "--tag", tag)
        paths = sorted(glob.glob(f"{OUT}/distill/{tag}/gold_seed*.json"))
        assert len(paths) == 2, paths
        means[lr] = statistics.mean(json.load(open(p))["dev"]["macro_f1"] for p in paths)
    best = max(LRS, key=means.get)  # ties: the first (smallest) learning rate
    with open(f"{OUT}/distill/C/{key}/lr_choice.json", "w") as f:
        json.dump({"student": hub_id, "seeds": LR_SEEDS, "mean_dev_macro_f1": means,
                   "chosen_lr": best}, f, indent=1)
    print(f"{key}: learning rate {best} (gold-only dev macro-F1 means {means})", flush=True)
    train(hub_id, "--arms", "gold,insample", "--seeds", MAIN_SEEDS, "--lr", best, *DISTILL,
          "--tag", f"C/{key}/main")
