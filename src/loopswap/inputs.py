"""Read local token rows or stream text without loading a model."""

import json
from itertools import islice
from pathlib import Path

import numpy as np


def records(source, *, dataset=False):
    if dataset:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError("Install loopswap[eval] to use datasets") from exc
        fields = str(source).split(":")
        if not fields[0] or len(fields) > 3:
            raise ValueError("Expected dataset name[:configuration[:split]]")
        name, config, split = (fields + ["", ""])[:3]
        yield from load_dataset(name, config or None, split=split or "test", streaming=True)
    else:
        with Path(source).open(encoding="utf8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def token_rows(path, dataset, model, tokenizer=None):
    if path is not None and dataset is not None:
        raise ValueError("Choose a file or dataset")
    if path is not None:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in (".pt", ".npy"):
            if suffix == ".pt":
                import torch

                data = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(data, torch.Tensor):
                    raise ValueError("Expected a token ID tensor")
                data = data.numpy()
            else:
                data = np.load(path, allow_pickle=False, mmap_mode="r")
            if data.ndim != 2:
                raise ValueError("Expected a 2D token ID array")
            yield from data
            return
        if suffix == ".txt":
            with path.open(encoding="utf8") as stream:
                rows = ({"text": line} for line in stream)
                yield from encode_rows(rows, model, tokenizer)
            return
        if suffix != ".jsonl":
            raise ValueError("Expected .txt, .jsonl, .npy or .pt")
    yield from encode_rows(records(dataset or path, dataset=dataset is not None), model, tokenizer)


def encode_rows(rows, model, tokenizer):
    for row in rows:
        if "token_ids" in row:
            yield np.asarray(row["token_ids"])
            continue
        text = row.get("prompt", row.get("text"))
        if not isinstance(text, str):
            raise ValueError("Each record requires token_ids, prompt or text")
        if not text.strip():
            continue
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        yield np.asarray(tokenizer.encode(text, add_special_tokens=False))


def windows(path, dataset, model, count, length, *, tokenizer=None, corpus=False):
    """Pack a token stream for scoring. Prefer separate, truncated rows for prompts."""
    if count < 1 or length < 1:
        raise ValueError("Expected a positive row count and length")
    if path is None and dataset is None:
        if corpus:
            raise ValueError("Scoring requires a real input corpus")
        return np.random.default_rng(42).integers(100, 4096, (count, length)), "synthetic"
    packed, pending = [], []
    stream = corpus or (path is not None and Path(path).suffix.lower() == ".txt")
    for row in token_rows(path, dataset, model, tokenizer):
        if row.ndim != 1 or row.dtype.kind not in "iu" or np.any(row < 0) or np.any(row > 2**31 - 1):
            raise ValueError("Token IDs must be nonnegative 32-bit integers")
        if not stream and not pending and len(row) >= length:
            packed.append(row[:length])
        else:
            pending.extend(row[: (count - len(packed)) * length].tolist())
            while len(pending) >= length and len(packed) < count:
                packed.append(pending[:length])
                del pending[:length]
        if len(packed) == count:
            return np.asarray(packed, dtype=np.int64), "dataset" if dataset else "file"
    raise ValueError(f"Input supplied {len(packed)} complete rows of length {length}, need {count}")


def add_source(parser, name="--prompts", required=False):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument(name, dest="prompts", type=Path, help="Local .pt, .npy, .jsonl or .txt input")
    group.add_argument("--dataset", help="Dataset name[:configuration[:split]]")


def weights_from(path):
    if path is None:
        return (1.0,) * 48
    raw = json.loads(Path(path).read_text())
    w = np.asarray(raw["weights"] if isinstance(raw, dict) else raw, dtype=float)
    if w.shape != (48,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Expected 48 positive finite visit weights")
    return tuple(w.tolist())


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def export_predictions(rows, output, field, batch_size, predict, prediction_field="prediction"):
    rows = iter(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf8") as stream:
        while batch := list(islice(rows, batch_size)):
            if any(not isinstance(row.get(field), str) for row in batch):
                raise ValueError(f"Expected a string field named {field}")
            answers = predict([row[field] for row in batch])
            for row, text in zip(batch, answers, strict=True):
                value = [text] if prediction_field == "output_list" else text
                stream.write(json.dumps({**row, prediction_field: value}, ensure_ascii=False) + "\n")
