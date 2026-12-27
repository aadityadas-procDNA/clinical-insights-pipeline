"""The context classifier run by ONNX Runtime: the same inputs and outputs as
context.model.ContextClassifier, without PyTorch.

    clf = OnnxClassifier.load("outputs/onnx/teacher", threads=4)
    clf.predict([{"sentence": "No fever.", "start": 3, "end": 8}])
    # [{"label": "absent", "scores": {"present": ..., "absent": ..., "uncertain": ...}}]

Folder layout (written by serve/onnx_export.py):

    model.onnx       the graph and weights: inputs input_ids, attention_mask, e_index
                     (int64; batch size and sequence length free), output logits [batch, 3]
    config.json      the PyTorch model's config, copied (labels, max_length)
    onnx.json        how it was exported: source repo and revision, torch version, opset
    tokenizer files  the same tokenizer, [E] and [/E] markers included

Tokenising is shared with PyTorch (context.inputs.encode). The tokenizer is read with the
`tokenizers` library (the Rust tokenizer that transformers' fast tokenizers wrap), not with
transformers: importing transformers imports torch whenever torch is installed. Same
tokenizer.json, same token ids (checked: 0 differences on the 1,748 dev examples). So the
ONNX Runtime image needs numpy, onnxruntime and tokenizers, and neither torch nor
transformers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from clinical_insights.context.inputs import encode


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)  # subtract the max: exp never overflows
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Tokenizer:
    """The members context.inputs.encode uses, on the `tokenizers` library alone."""

    def __init__(self, folder: Path):
        from tokenizers import Tokenizer as RustTokenizer

        self._tok = RustTokenizer.from_file(str(folder / "tokenizer.json"))
        self._tok.no_truncation()  # encode() crops around the entity itself
        self._tok.no_padding()
        cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.cls_token_id = self._id(cfg["cls_token"])
        self.sep_token_id = self._id(cfg["sep_token"])
        self.pad_token_id = self._id(cfg["pad_token"])

    def _id(self, token: str) -> int:
        i = self._tok.token_to_id(token)
        if i is None:
            raise ValueError(f"token {token!r} is not in the vocabulary")
        return i

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": self._tok.encode(text, add_special_tokens=add_special_tokens).ids}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._id(token)


class OnnxClassifier:
    def __init__(self, session, tokenizer, config: dict, export_info: dict):
        self.session, self.tokenizer, self.config = session, tokenizer, config
        self.export_info = export_info
        self.labels: list[str] = list(config["labels"])
        self.max_length: int = config["max_length"]

    @classmethod
    def load(cls, folder: str | Path, *, threads: int | None = None) -> OnnxClassifier:
        """threads: ONNX Runtime's intra-op threads (one batch spread over this many cores),
        the counterpart of torch.set_num_threads. None lets ONNX Runtime choose."""
        import onnxruntime as ort

        folder = Path(folder)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.inter_op_num_threads = 1  # one graph, run in order; parallelism is inside ops
        if threads:
            opts.intra_op_num_threads = threads
        session = ort.InferenceSession(str(folder / "model.onnx"), opts,
                                       providers=["CPUExecutionProvider"])
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        info = json.loads((folder / "onnx.json").read_text(encoding="utf-8"))
        return cls(session, Tokenizer(folder), config, info)

    def predict(self, items: list[dict], batch_size: int = 32) -> list[dict]:
        """items: dicts with sentence, start, end (character offsets, end exclusive).
        Batching as ContextClassifier.predict: each batch padded to its longest item."""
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
            ids = np.full((len(chunk), width), self.tokenizer.pad_token_id, dtype=np.int64)
            mask = np.zeros((len(chunk), width), dtype=np.int64)
            for r, x in enumerate(chunk):
                ids[r, :len(x["input_ids"])] = x["input_ids"]
                mask[r, :len(x["input_ids"])] = 1
            e_idx = np.array([x["e_index"] for x in chunk], dtype=np.int64)
            (logits,) = self.session.run(
                ["logits"], {"input_ids": ids, "attention_mask": mask, "e_index": e_idx})
            for p in softmax(logits.astype(np.float32)).tolist():
                out.append({"label": self.labels[max(range(len(p)), key=p.__getitem__)],
                            "scores": dict(zip(self.labels, p, strict=True))})
        return out
