import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
VARIANTS = ("fp32", "int8")


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def session_for(variant, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(CACHE / f"{variant}.onnx"), options, providers=["CPUExecutionProvider"]
    )


def feed_for(data, indices, width):
    return {key: np.ascontiguousarray(data[key][indices, :width]) for key in INPUTS}


def measure(variant, threads, runs, warmup, seed):
    start_rss = peak_rss_mib()
    session = session_for(variant, threads)
    with np.load(CACHE / "validation.npz") as file:
        data = dict(file.items())
    lengths = data["lengths"]
    rng = np.random.default_rng(seed)
    all_rows = np.arange(len(lengths))
    short_rows = all_rows[lengths <= 32]
    dynamic_rows = rng.choice(all_rows, size=runs, replace=runs > len(all_rows))
    # Reuse the same texts at every fixed width so only padding changes.
    fixed_rows = rng.choice(short_rows, size=runs, replace=runs > len(short_rows))
    latency = {}
    for shape in ("dynamic", "32", "64", "128"):
        indices = dynamic_rows if shape == "dynamic" else fixed_rows
        feeds = [
            feed_for(data, slice(i, i + 1), lengths[i] if shape == "dynamic" else int(shape))
            for i in indices
        ]
        for n in range(warmup):
            session.run(["logits"], feeds[n % len(feeds)])
        samples = []
        for feed in feeds:
            start = time.perf_counter_ns()
            session.run(["logits"], feed)
            samples.append((time.perf_counter_ns() - start) / 1e6)
        latency[shape] = samples
    return {"latency_ms": latency, "peak_rss_mib": peak_rss_mib(),
            "before_model_peak_rss_mib": start_rss}


def evaluate(variant, threads):
    session = session_for(variant, threads)
    with np.load(CACHE / "validation.npz") as file:
        data = dict(file.items())
    lengths = data["lengths"]
    logits = []
    for start in range(0, len(lengths), 8):
        batch = slice(start, start + 8)
        feed = feed_for(data, batch, int(lengths[batch].max()))
        logits.extend(session.run(["logits"], feed)[0].tolist())
    return {"logits": logits, "labels": data["labels"].tolist(), "idx": data["idx"].tolist(),
            "lengths": lengths.tolist()}


def scores(predicted, labels):
    f1 = []
    for label in (0, 1):
        positives = predicted == label
        actual = labels == label
        f1.append(2 * np.count_nonzero(positives & actual) / (positives.sum() + actual.sum()))
    return {"accuracy": float(np.mean(predicted == labels)), "macro_f1": float(np.mean(f1)),
            "correct": int(np.count_nonzero(predicted == labels))}


def run_worker(mode, variant, args, seed=0):
    command = [sys.executable, __file__, "--worker", mode, "--variant", variant,
               "--threads", str(args.threads), "--runs", str(args.runs),
               "--warmup", str(args.warmup), "--seed", str(seed)]
    return json.loads(subprocess.check_output(command, text=True))


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main(args):
    RESULTS.mkdir(exist_ok=True)
    metadata = json.loads((CACHE / "preparation.json").read_text())
    print("SST-2 validation: FP32 and INT8", flush=True)
    fp32 = run_worker("quality", "fp32", args)
    int8 = run_worker("quality", "int8", args)
    if fp32["idx"] != int8["idx"] or fp32["labels"] != int8["labels"]:
        raise ValueError("Quality runs used different validation examples")
    labels = np.asarray(fp32["labels"])
    base_pred = np.argmax(fp32["logits"], axis=1)
    quant_pred = np.argmax(int8["logits"], axis=1)
    base_ok, quant_ok = base_pred == labels, quant_pred == labels
    delta = quant_ok.astype(int) - base_ok.astype(int)
    rng = np.random.default_rng(args.seed)
    bootstrap = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    quality = {
        "fp32": scores(base_pred, labels),
        "int8": scores(quant_pred, labels),
        "changed_labels": int(np.count_nonzero(base_pred != quant_pred)),
        "fp32_only_correct": int(np.count_nonzero(base_ok & ~quant_ok)),
        "int8_only_correct": int(np.count_nonzero(quant_ok & ~base_ok)),
        "accuracy_delta_pp": float(100 * delta.mean()),
        "accuracy_delta_ci95_pp": (100 * np.percentile(bootstrap, [2.5, 97.5])).tolist(),
        "max_length": max(fp32["lengths"]),
        "median_length": float(np.median(fp32["lengths"])),
    }

    runs = {variant: [] for variant in VARIANTS}
    for repeat in range(args.repeats):
        order = VARIANTS if repeat % 2 == 0 else VARIANTS[::-1]
        for variant in order:
            print(f"Timing {variant}, repeat {repeat + 1}/{args.repeats}", flush=True)
            runs[variant].append(run_worker("timing", variant, args, args.seed + repeat))
    summary = []
    for shape in ("dynamic", "32", "64", "128"):
        for variant in VARIANTS:
            samples = np.concatenate([run["latency_ms"][shape] for run in runs[variant]])
            summary.append({
                "shape": shape, "variant": variant, "samples": len(samples),
                "mean_ms": float(samples.mean()), "p50_ms": float(np.median(samples)),
                "p95_ms": float(np.percentile(samples, 95)),
                "p99_ms": float(np.percentile(samples, 99)),
                "serial_requests_per_s": float(1000 / samples.mean()),
            })
    environment = {
        "cpu": cpu_name(), "arch": platform.machine(), "os": platform.platform(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "python": platform.python_version(), "onnxruntime": ort.__version__,
        "numpy": np.__version__, "threads": args.threads, "warmup_per_shape": args.warmup,
        "runs_per_shape": args.runs, "repeats": args.repeats, "seed": args.seed,
        "batch_latency": 1, "batch_quality": 8, "provider": "CPUExecutionProvider",
        "graph_optimization": "ORT_ENABLE_EXTENDED",
    }
    result = {"preparation": metadata, "environment": environment, "quality": quality,
              "timing": summary, "runs": runs}
    (RESULTS / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    with (RESULTS / "timing.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (RESULTS / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["idx", "label", "wordpiece_length", "fp32_prediction", "int8_prediction"])
        writer.writerows(zip(fp32["idx"], labels, fp32["lengths"], base_pred, quant_pred))
    print(json.dumps({"quality": quality, "timing": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", choices=["timing", "quality"])
    parser.add_argument("--variant", choices=VARIANTS)
    config = parser.parse_args()
    if min(config.threads, config.runs, config.repeats, config.warmup) < 1:
        parser.error("threads, runs, repeats and warmup must be positive")
    if config.worker == "timing":
        print(json.dumps(measure(config.variant, config.threads, config.runs,
                                 config.warmup, config.seed)))
    elif config.worker == "quality":
        print(json.dumps(evaluate(config.variant, config.threads)))
    else:
        main(config)
