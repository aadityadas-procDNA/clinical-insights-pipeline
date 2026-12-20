"""The entity-marker context classifier: definition, saving, loading, prediction.

Saved layout (a local folder or a Hugging Face model repo):

    config.json        format tag, labels, max_length, base model name, and the
                       encoder's architecture config
    model.safetensors  weights. safetensors stores plain tensors only; a pickled
                       .pt file can execute code when loaded.
    tokenizer.json     the base tokenizer plus the [E] [/E] marker tokens

Loading builds the encoder from the stored architecture config and fills in
the saved weights, so it never downloads the base model's 440 MB of weights.

    clf = ContextClassifier.load("outputs/hub/context-pubmedbert")   # or a Hub repo id
    clf.predict([{"sentence": "No fever.", "start": 3, "end": 8}])
    # [{"label": "absent", "scores": {"present": ..., "absent": ..., "uncertain": ...}}]
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from clinical_insights.context import HUB_MODEL, HUB_REVISION, LABELS  # noqa: F401
from clinical_insights.context.inputs import E_END, E_START, encode

FORMAT = "clinical-insights/entity-marker-classifier/v1"


class MarkerClassifier(nn.Module):
    """encoder -> hidden state at the [E] marker -> dropout -> linear (one logit per label)."""

    def __init__(self, encoder: nn.Module, n_labels: int = len(LABELS)):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(encoder.config.hidden_size, n_labels)

    @classmethod
    def from_base(cls, model_name: str, vocab_size: int) -> MarkerClassifier:
        """Start of fine-tuning: pretrained encoder, room for the two marker tokens."""
        encoder = AutoModel.from_pretrained(model_name)
        encoder.resize_token_embeddings(vocab_size)
        return cls(encoder)

    def forward(self, input_ids, attention_mask, e_index):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        marker = hidden[torch.arange(hidden.size(0), device=hidden.device), e_index]
        return self.head(self.dropout(marker))


def classifier_from_state(base_model: str, vocab_size: int, state: dict) -> MarkerClassifier:
    """Rebuild a fine-tuned classifier from its state dict. Fetches only the base model's
    architecture config (a small JSON file), not its weights."""
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(base_model, vocab_size=vocab_size))
    model = MarkerClassifier(encoder)
    model.load_state_dict(state)
    return model.eval()


def save_classifier(model: MarkerClassifier, tokenizer, out_dir: Path, *, base_model: str,
                    max_length: int, extra: dict | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, out_dir / "model.safetensors", metadata={"format": "pt"})
    tokenizer.save_pretrained(out_dir)
    config = {"format": FORMAT, "base_model": base_model, "labels": list(LABELS),
              "max_length": max_length, "marker_tokens": [E_START, E_END],
              "encoder": model.encoder.config.to_dict(), **(extra or {})}
    (out_dir / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")


class ContextClassifier:
    """Inference wrapper: (sentence, entity span) -> label and class probabilities."""

    def __init__(self, model: MarkerClassifier, tokenizer, config: dict, device: torch.device):
        self.model, self.tokenizer, self.config, self.device = model, tokenizer, config, device
        self.labels: list[str] = list(config["labels"])
        self.max_length: int = config["max_length"]

    @classmethod
    def load(cls, source: str | Path, *, revision: str | None = None,
             device: str | None = None) -> ContextClassifier:
        """source: a local folder, or a Hugging Face repo id (downloaded and cached)."""
        path = Path(source)
        if not path.is_dir():
            if isinstance(source, Path) or str(source).startswith((".", "/", "\\", "~")) \
                    or ":" in str(source) or str(source).count("/") > 1:
                raise FileNotFoundError(f"no model folder at {source}")
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(source), revision=revision))
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} folder")
        enc = dict(config["encoder"])
        encoder = AutoModel.from_config(AutoConfig.for_model(enc.pop("model_type"), **enc))
        state = load_file(path / "model.safetensors")
        # The pooler (a sentence-level layer the classifier never uses) may or may not
        # have been saved; match the saved weights rather than assume.
        if getattr(encoder, "pooler", None) is not None and not any(
                k.startswith("encoder.pooler.") for k in state):
            encoder.pooler = None
        model = MarkerClassifier(encoder, len(config["labels"]))
        model.load_state_dict(state)  # strict: every key must match
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return cls(model.to(dev).eval(), AutoTokenizer.from_pretrained(path), config, dev)

    @torch.inference_mode()
    def predict(self, items: list[dict], batch_size: int = 32) -> list[dict]:
        """items: dicts with sentence, start, end (character offsets, end exclusive)."""
        for it in items:
            if not 0 <= it["start"] < it["end"] <= len(it["sentence"]):
                raise ValueError(f"bad entity span {it['start']}:{it['end']} for a sentence "
                                 f"of length {len(it['sentence'])}")
        enc = [encode(self.tokenizer, it["sentence"], it["start"], it["end"], self.max_length)
               for it in items]
        out = []
        for k in range(0, len(enc), batch_size):
            chunk = enc[k:k + batch_size]
            width = max(len(x["input_ids"]) for x in chunk)
            ids = torch.full((len(chunk), width), self.tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for r, x in enumerate(chunk):
                ids[r, :len(x["input_ids"])] = torch.tensor(x["input_ids"])
                mask[r, :len(x["input_ids"])] = 1
            e_idx = torch.tensor([x["e_index"] for x in chunk])
            probs = self.model(ids.to(self.device), mask.to(self.device),
                               e_idx.to(self.device)).float().softmax(-1).cpu()
            for p in probs.tolist():
                out.append({"label": self.labels[max(range(len(p)), key=p.__getitem__)],
                            "scores": dict(zip(self.labels, p, strict=True))})
        return out
