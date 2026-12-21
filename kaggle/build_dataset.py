"""Build the folder for the private Kaggle dataset (wheel + data + BUILD_INFO).

    uv run python kaggle/build_dataset.py            # -> outputs/kaggle_dataset/
    cd outputs/kaggle_dataset
    uvx --from kaggle --with six kaggle datasets version -p . -m "<message>"

Refuses to build from a dirty working tree, so the commit recorded in
BUILD_INFO.json is exactly the code inside the wheel.
"""
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "kaggle_dataset"
DATA = REPO / "data" / "processed" / "maccrobat_context.jsonl"
# BioScope-derived OOD examples (CC BY 2.0; redistributable with attribution).
# NegEx is NOT included: its source has no licence, so the Kaggle job downloads it itself.
OOD = REPO / "data" / "processed" / "ood_bioscope.jsonl"
# Distillation step-0 teacher logits (results/distill/teacher), flattened to one file
# per signal because Kaggle datasets are flat.
TEACHER = REPO / "results" / "distill" / "teacher"
METADATA = {
    "title": "clinical-insights-context",
    "id": "aadityavardhan/clinical-insights-context",
    "licenses": [{"name": "CC-BY-4.0"}],
    "subtitle": "MACCROBAT2020 context examples (CC BY 4.0), BioScope OOD (CC BY 2.0), wheel",
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def main() -> None:
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("working tree has uncommitted changes; commit first")
    commit = git("rev-parse", "HEAD")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    dist = REPO / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    subprocess.check_call(["uv", "build", "--wheel", "--out-dir", str(dist)], cwd=REPO)
    (wheel,) = dist.glob("*.whl")
    shutil.copy(wheel, OUT)
    shutil.copy(DATA, OUT)
    if OOD.exists():
        shutil.copy(OOD, OUT)
    if (TEACHER / "folds.json").exists():
        from clinical_insights.context.distill import write_teacher_files
        write_teacher_files(TEACHER, OUT)
    built = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    (OUT / "BUILD_INFO.json").write_text(json.dumps({"git_commit": commit, "built": built}))
    (OUT / "dataset-metadata.json").write_text(json.dumps(METADATA, indent=2))
    print(f"built {OUT} from {commit[:7]}: {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
