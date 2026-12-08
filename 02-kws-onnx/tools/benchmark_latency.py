"""Median latency benchmark for the exported ONNX KWS pipeline.

Mirrors the measurement procedure used for the Work 2 constraint: one-second
16 kHz input, feature extraction and classifier timed separately, median over
N runs after a warm-up phase. Synthetic input is used so the benchmark does not
depend on the dataset.

Usage:
    python tools/benchmark_latency.py --runs 200
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FRONTEND = BASE_DIR / "models" / "Group3_frontend.onnx"
DEFAULT_MODEL = BASE_DIR / "models" / "Group3_model.onnx"


def time_session(session: ort.InferenceSession, feed: dict[str, np.ndarray], runs: int) -> list[float]:
    """Return per-run latencies in milliseconds for one session."""
    for _ in range(10):
        session.run(None, feed)

    latencies: list[float] = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        session.run(None, feed)
        latencies.append((time.perf_counter_ns() - start) / 1e6)
    return latencies


def main() -> int:
    parser = argparse.ArgumentParser(description="ONNX KWS latency benchmark")
    parser.add_argument("--frontend", type=Path, default=DEFAULT_FRONTEND)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for path in (args.frontend, args.model):
        if not path.is_file():
            parser.error(f"missing ONNX file: {path}")

    session_options = ort.SessionOptions()
    frontend = ort.InferenceSession(
        str(args.frontend), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    model = ort.InferenceSession(
        str(args.model), sess_options=session_options, providers=["CPUExecutionProvider"]
    )

    rng = np.random.default_rng(args.seed)
    waveform = rng.standard_normal((1, 1, 16000), dtype=np.float32)
    features = frontend.run(None, {"input": waveform})[0]

    frontend_latencies = time_session(frontend, {"input": waveform}, args.runs)
    model_latencies = time_session(model, {"input": features}, args.runs)
    total_latencies = [a + b for a, b in zip(frontend_latencies, model_latencies, strict=True)]

    report = {
        "runs": args.runs,
        "frontend_ms": {
            "median": statistics.median(frontend_latencies),
            "p95": statistics.quantiles(frontend_latencies, n=20)[18],
        },
        "model_ms": {
            "median": statistics.median(model_latencies),
            "p95": statistics.quantiles(model_latencies, n=20)[18],
        },
        "total_ms": {
            "median": statistics.median(total_latencies),
            "p95": statistics.quantiles(total_latencies, n=20)[18],
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
