import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CACHE = Path(__file__).resolve().parent / ".cache"
MODEL = "textattack/bert-base-uncased-SST-2"
MODEL_REV = "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2"
DATA = "stanfordnlp/sst2"
DATA_REV = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


class BertLogits(torch.nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


def download(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urlopen(url, timeout=60) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.replace(path)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_fp32(model_dir, example):
    torch.set_num_threads(2)
    bert = AutoModelForSequenceClassification.from_pretrained(
        model_dir, attn_implementation="eager", local_files_only=True
    ).eval()
    model = BertLogits(bert).eval()
    args = tuple(torch.from_numpy(example[name]) for name in INPUTS)
    axes = {name: {0: "batch", 1: "sequence"} for name in INPUTS}
    axes["logits"] = {0: "batch"}
    with torch.inference_mode():
        expected = model(*args).numpy()
        torch.onnx.export(
            model, args, CACHE / "fp32.onnx",
            input_names=list(INPUTS), output_names=["logits"],
            dynamic_axes=axes, opset_version=17, dynamo=False,
        )
    return sum(p.numel() for p in bert.parameters()), expected


def quantize(fp32, int8):
    graph = onnx.load(fp32).graph
    initializers = {tensor.name for tensor in graph.initializer}
    # A constant right operand selects linear projections and leaves QKᵀ and AV in FP32.
    targets = [
        node.name for node in graph.node
        if node.op_type == "MatMul" and node.input[1] in initializers
    ]
    del graph
    if len(targets) != 72:
        raise ValueError(f"Expected 72 encoder projections, found {len(targets)}")

    # Keep one scale per output channel for weights and compute activation scales at runtime.
    quantize_dynamic(
        fp32, int8,
        op_types_to_quantize=["MatMul"],
        nodes_to_quantize=targets,
        weight_type=QuantType.QInt8,
        per_channel=True,
        extra_options={"MatMulConstBOnly": True},
    )
    graph = onnx.load(int8).graph
    int_ops = sum(node.op_type == "MatMulInteger" for node in graph.node)
    if int_ops != len(targets):
        raise ValueError(f"Expected {len(targets)} INT8 operations, found {int_ops}")
    return int_ops


def main():
    model_dir = CACHE / "model"
    base = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REV}"
    for name in ("config.json", "vocab.txt", "tokenizer_config.json",
                 "special_tokens_map.json", "pytorch_model.bin"):
        download(f"{base}/{name}", model_dir / name)
    validation = CACHE / "validation.parquet"
    download(
        f"https://huggingface.co/datasets/{DATA}/resolve/{DATA_REV}"
        "/data/validation-00000-of-00001.parquet", validation
    )

    data = pq.read_table(validation, columns=["sentence", "label", "idx"])
    labels = np.asarray(data["label"].to_pylist(), dtype=np.int64)
    if len(labels) != 872 or set(labels) != {0, 1}:
        raise ValueError("Unexpected SST-2 validation split")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokens = tokenizer(data["sentence"].to_pylist(), padding=False)["input_ids"]
    lengths = np.array([len(row) for row in tokens], dtype=np.int64)
    if lengths.max() > 128:
        raise ValueError("Validation contains an input longer than 128 tokens")
    encoded = tokenizer.pad(
        {"input_ids": tokens, "token_type_ids": [[0] * len(row) for row in tokens]},
        padding="max_length", max_length=128, return_tensors="np",
    )
    arrays = {name: encoded[name].astype(np.int64) for name in INPUTS}
    example = {name: array[:4, :64].copy() for name, array in arrays.items()}
    fp32 = CACHE / "fp32.onnx"
    int8 = CACHE / "int8.onnx"
    count, expected = export_fp32(model_dir, example)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(str(fp32), options, providers=["CPUExecutionProvider"])
    actual = session.run(["logits"], example)[0]
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    max_error = float(np.max(np.abs(actual - expected)))
    del session

    int_ops = quantize(fp32, int8)
    np.savez(
        CACHE / "validation.npz", **arrays, labels=labels, lengths=lengths,
        idx=np.asarray(data["idx"].to_pylist(), dtype=np.int64),
    )
    metadata = {
        "model": MODEL, "model_revision": MODEL_REV, "dataset": DATA,
        "dataset_revision": DATA_REV, "examples": len(labels),
        "model_sha256": sha256(model_dir / "pytorch_model.bin"),
        "validation_sha256": sha256(validation),
        "parameter_count": count, "max_export_logit_error": max_error,
        "int8_matmul_count": int_ops, "onnx_opset": 17,
        "fp32_bytes": fp32.stat().st_size, "int8_bytes": int8.stat().st_size,
    }
    (CACHE / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
