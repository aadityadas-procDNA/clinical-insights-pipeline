"""The model cards' section on the ONNX files and the HTTP API (phase 6).

Both card writers (context/export.py for the teacher, context/export_student.py for the
student) append this section. Like the rest of each card, every number is read from results/:
the ONNX verification and speed run (results/serving/onnx/onnx.json) and the Docker image
measurement (results/serving/docker/image_onnx.json).
"""
from __future__ import annotations

import json
from pathlib import Path

from clinical_insights.paths import REPO_ROOT
from clinical_insights.serve.settings import MODELS, ONNX_REVISIONS, ONNX_SUBFOLDER

SERVING = REPO_ROOT / "results" / "serving"
GITHUB = "https://github.com/aadityadas-procDNA/clinical-insights-pipeline"
EXAMPLE = {"sentence": "The patient denied chest pain.", "entity": "chest pain"}


def serving_section(name: str, speed_note: str = "", serving: Path = SERVING) -> str:
    """Markdown for one model's card, ending in a blank line so the next heading follows.
    speed_note: a sentence appended to the speed bullet, e.g. how it relates to other timings
    on the same card."""
    onnx_run = json.loads((serving / "onnx" / "onnx.json").read_text(encoding="utf-8"))
    image = json.loads((serving / "docker" / "image_onnx.json").read_text(encoding="utf-8"))
    m = onnx_run["models"][name]
    export, verify, speed, mem = m["export"], m["verify"], m["speed"], m["memory"]
    _, revision = MODELS[name]
    if export["revision"] != revision:
        raise ValueError(f"{name}: ONNX was exported from {export['revision']}, "
                         f"but the card's weights are {revision}")
    onnx_revision = ONNX_REVISIONS[name]
    if onnx_revision is None:
        raise ValueError(f"{name}: no published ONNX revision in settings.ONNX_REVISIONS")
    if name not in image["models"]:
        raise ValueError(f"{name} is not in the measured Docker image ({image['models']})")
    env = onnx_run["environment"]
    b1, b32 = speed["batch1"], speed["batch32"]
    f1 = verify["dev_macro_f1"]
    body = json.dumps({"model": name, "items": [EXAMPLE]})
    others = sorted(m for m in image["models"] if m != name)
    held = "this model and the " + " and the ".join(others) if others else "this model"
    note = f"\n  {speed_note}" if speed_note else ""
    return f"""## ONNX files and an HTTP API

`{ONNX_SUBFOLDER}/` holds an ONNX export of these same weights: `model.onnx` (the graph),
`model.onnx.data` (the weights), the tokenizer, and `verification.json`. Exported with
`{export['exporter']}` (torch {export['torch']}, opset {export['opset']}). It runs without
torch or transformers: ONNX Runtime and the `tokenizers` library are enough.

- **Same labels.** On all {verify['n']:,} dev examples, {verify['labels_changed']} labels
  changed, and the largest probability difference was {verify['max_abs_prob_diff']:.1e}.
  Dev macro-F1: {f1['onnx']:.3f} with ONNX Runtime, {f1['pytorch']:.3f} with PyTorch.
- **Speed**, ms per entity on a Kaggle {env['cpu']} with {env['threads']} threads
  (`results/serving/onnx/onnx.json`):
  batch 1, {b1['onnx_ms_per_entity']:.1f} with ONNX Runtime and {b1['pytorch_ms_per_entity']:.1f}
  with PyTorch ({b1['pytorch_over_onnx']:.2f}× faster);
  batch 32, {b32['onnx_ms_per_entity']:.1f} and {b32['pytorch_ms_per_entity']:.1f}.{note}
- **Memory** once loaded: {mem['onnx']['rss_ready_mb']:.0f} MB with ONNX Runtime,
  {mem['pytorch']['rss_ready_mb']:.0f} MB with PyTorch.

The project's FastAPI service runs it on ONNX Runtime by default (`POST /context`). Its Docker
image holds {held} ({image['image_bytes'] / 1e6:,.0f} MB) and starts without network access:

```bash
git clone {GITHUB}
cd clinical-insights-pipeline
docker build -t context-api:onnx .
docker run --rm -p 8000:8000 context-api:onnx   # API docs at http://127.0.0.1:8000/docs
curl -s http://127.0.0.1:8000/context -H "content-type: application/json" \\
  -d '{body}'
```

The service loads this repo at pinned commits: `{revision[:7]}` for the PyTorch weights and
`{onnx_revision[:7]}` for `{ONNX_SUBFOLDER}/`. Endpoints, settings and measurements are in
[the README's serving section]({GITHUB}#serving-phase-6-fastapi-and-onnx-runtime).

"""
