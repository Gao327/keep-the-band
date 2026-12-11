"""Measure sequential CPU inference time per model hop, excluding device I/O."""
import argparse
import json
import platform
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from pipeline import HOP, RATE, Separator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--head")
    parser.add_argument("--hops", type=int, default=8192)
    args = parser.parse_args()
    if args.hops < 1:
        parser.error("--hops must be positive")
    warmup = 256
    audio = np.random.default_rng(20261211).normal(
        size=(warmup + args.hops, HOP, 2)).astype(np.float32) * 0.12
    modes = {"baseline": (False, None), "swap": (True, None)}
    if args.head:
        modes.update(learned=(False, args.head), combined=(True, args.head))
    result = {"ort": ort.__version__, "platform": platform.platform(), "warmup": warmup,
              "timed_hops_per_mode": args.hops, "budget_ms": 1000 * HOP / RATE,
              "notes": "Unpaced single-process CPU inference on fixed stereo noise, no device I/O.",
              "modes": {}}
    for name, (swap, head) in modes.items():
        sep = Separator(args.model, swap=swap, head=head)
        for block in audio[:warmup]:
            sep.step(block)
        times = np.empty(args.hops)
        for i, block in enumerate(audio[warmup:]):
            t = perf_counter_ns()
            sep.step(block)
            times[i] = (perf_counter_ns() - t) / 1e6
        p50, p95, p99 = np.percentile(times, [50, 95, 99])
        result["modes"][name] = {"median_ms": float(p50), "p95_ms": float(p95),
            "p99_ms": float(p99), "max_ms": float(times.max()),
            "over_budget": int(sum(times > result["budget_ms"]))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
