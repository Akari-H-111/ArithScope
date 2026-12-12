from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import signal
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from arithscope.bias import _check_positions
from arithscope.evidence import EvidenceConfig, EvidenceHead
from experiments.streaming_evidence import EvidenceState, StreamingEvidence, _prefix_hits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = HERE / "protocol.json"
SOURCE_FILES = (
    "arithscope/__init__.py",
    "arithscope/arith.py",
    "arithscope/bias.py",
    "arithscope/evidence.py",
    "experiments/streaming_evidence.py",
)


class MPSStreamingEvidence(StreamingEvidence):
    def counts(self, tokens, positions, key_padding_mask, *, state=None):
        batch, n = tokens.shape
        vocab = self.head.w_out.size(1)
        if tokens.device.type != "mps" or positions.device != tokens.device or key_padding_mask.device != tokens.device:
            raise ValueError("MPS inputs required")
        if int(tokens.min()) < 0 or int(tokens.max()) >= vocab:
            raise ValueError("token outside input vocabulary")
        _check_positions(positions, positions)
        hist = tokens.new_zeros(batch, self.width, vocab) if state is None else state.histogram.clone()
        beta = self.head.kernel.beta
        weights = (beta / self.phi) @ self.transform.float()
        pos = positions.long().expand(batch, n)
        valid = key_padding_mask.to(tokens)
        counts = weights.new_zeros(batch, n, vocab)
        for k, d in enumerate(self.divisors):
            bins = self.starts[k] + pos.remainder(d)
            hits = _prefix_hits(hist, bins, tokens, valid)
            counts.add_(weights[k] * hits.float())
        return counts, EvidenceState(self.divisors, hist)


def inputs(cfg, n):
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed_plus_length"] + n)
    shape = (cfg["batch"], n)
    tokens = torch.randint(cfg["vocab"], shape, generator=gen)
    positions = torch.randperm(n, generator=gen)
    mask = torch.rand(shape, generator=gen) >= cfg["mask_keep_threshold"]
    return tokens, positions, mask


def head(cfg):
    vocab = cfg["vocab"]
    model = EvidenceHead(EvidenceConfig(orders=tuple(cfg["orders"])), vocab, vocab).eval()
    model.w_out.copy_(torch.eye(vocab))
    return model


def compare(got, expected, atol, rtol):
    if not torch.isfinite(got).all() or not torch.isfinite(expected).all():
        raise ValueError("nonfinite evidence output")
    torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
    return (got - expected).abs().max().item()


def check(dense, stream, reference, reference_stream, cpu_args, args, parity):
    ref = reference(*cpu_args)
    if not ref.any():
        raise ValueError("zero reference")
    ref_stream, ref_state = reference_stream(*cpu_args)
    dense_out = dense(*args)
    stream_out, state = stream(*args)
    if any(out.device.type != "mps" or out.dtype != torch.float32 for out in (dense_out, stream_out)):
        raise ValueError("FP32 MPS outputs required")
    if state.histogram.device.type != "mps":
        raise ValueError("MPS histogram required")

    n = args[1].numel()
    cut = n // 2
    left, snapshot = stream(*(x[..., :cut] for x in args))
    saved = snapshot.histogram.cpu()
    right, final = stream(*(x[..., cut:] for x in args), state=snapshot)
    resumed = torch.cat((left, right), dim=1).cpu()
    if not torch.equal(snapshot.histogram.cpu(), saved):
        raise ValueError("stream snapshot changed")
    for histogram in (state.histogram, final.histogram):
        torch.testing.assert_close(histogram.cpu(), ref_state.histogram, atol=0, rtol=0)

    ref_tol = parity["reference_atol"], parity["reference_rtol"]
    mps_tol = parity["mps_atol"], parity["mps_rtol"]
    dense_cpu, stream_cpu = dense_out.cpu(), stream_out.cpu()
    return {
        "cpu_stream_vs_cpu_dense": compare(ref_stream, ref, *ref_tol),
        "mps_dense_vs_cpu_dense": compare(dense_cpu.double(), ref, *mps_tol),
        "mps_stream_vs_cpu_dense": compare(stream_cpu.double(), ref, *mps_tol),
        "mps_stream_vs_mps_dense": compare(stream_cpu, dense_cpu, *mps_tol),
        "mps_resumed_vs_mps_dense": compare(resumed, dense_cpu, *mps_tol),
        "mps_resumed_vs_mps_stream": compare(resumed, stream_cpu, *mps_tol),
        "histograms_exact": True,
        "snapshot_unchanged": True,
    }


def process_snapshot():
    lines = subprocess.check_output(["ps", "-Ao", "pcpu,comm", "-r"], text=True).splitlines()[1:9]
    processes = []
    for line in lines:
        cpu, command = line.split(maxsplit=1)
        processes.append({"cpu_pct": float(cpu), "command": Path(command).name})
    return processes


def timed_forward(run, args):
    torch.mps.synchronize()
    start = time.perf_counter_ns()
    output = run(*args)
    torch.mps.synchronize()
    elapsed = time.perf_counter_ns() - start
    del output
    return elapsed / 1_000_000


@torch.inference_mode()
def run(protocol, report):
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    cfg = protocol["inputs"]
    cpu_ref = head(cfg).double()
    cpu_stream = StreamingEvidence(cpu_ref).eval()
    dense = head(cfg).float().to("mps")
    stream = MPSStreamingEvidence(dense).eval()
    report["implementations"] = {
        "dense": "EvidenceHead with FP32 buffer transfer",
        "streaming": "MPSStreamingEvidence with FP32 projection and accumulation",
        "prefix": "repository_prefix_hits",
        "histogram_dtype": "int64",
    }
    report["compatibility_probes"] = {}
    probe_args = tuple(x.to("mps") for x in inputs(cfg, 8))
    probes = {
        "unmodified_dense_transfer": lambda: head(cfg).to("mps"),
        "unmodified_stream_forward": lambda: StreamingEvidence(dense)(*probe_args),
    }
    for name, probe in probes.items():
        try:
            probe()
            torch.mps.synchronize()
        except (TypeError, RuntimeError, NotImplementedError) as error:
            report["compatibility_probes"][name] = str(error)
        else:
            report["compatibility_probes"][name] = "pass"

    cases = []
    for n in cfg["lengths"]:
        report["stage"] = f"parity_n{n}"
        cpu_args = inputs(cfg, n)
        args = tuple(x.to("mps") for x in cpu_args)
        row = {"n": n, "parity": check(dense, stream, cpu_ref, cpu_stream, cpu_args, args, protocol["parity"])}
        report["rows"].append(row)
        cases.append((args, row))

    timing = protocol["timing"]
    report["processes_before_timing"] = process_snapshot()
    arms = {"dense": dense, "stream": stream}
    order = ("dense", "stream")
    inverse = order[::-1]
    report["first_arm"] = [(order if i % 2 == 0 else inverse)[0] for i in range(timing["alternating_pairs"])]
    for args, row in cases:
        report["stage"] = f"timing_n{row['n']}"
        for i in range(timing["warmups_per_arm"]):
            for name in (order if i % 2 == 0 else inverse):
                arms[name](*args)
                torch.mps.synchronize()
        samples = {name: [] for name in order}
        for i in range(timing["alternating_pairs"]):
            for name in (order if i % 2 == 0 else inverse):
                samples[name].append(timed_forward(arms[name], args))
        row["samples_ms"] = samples
        row["median_ms"] = {name: statistics.median(values) for name, values in samples.items()}
    report["processes_after_timing"] = process_snapshot()


def timeout(*_):
    raise TimeoutError("MPS pilot exceeded the wall limit")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    start = time.monotonic()
    with args.output.open("x") as output:
        report = {
            "suite": protocol["suite"],
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "backend": "mps",
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "torch": str(torch.__version__),
            "macos": platform.mac_ver()[0],
            "machine": platform.machine(),
            "hardware": subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "timing_classification": protocol["timing"]["classification"],
            "sha256": {
                str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (PROTOCOL, Path(__file__).resolve(), *(ROOT / name for name in SOURCE_FILES))
            },
            "rows": [],
        }
        try:
            report["stage"] = "setup"
            for key in ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH"):
                if os.environ.get(key, "0") != "0":
                    raise ValueError(f"{key} must be disabled")
            torch.set_num_threads(protocol["compute"]["cpu_threads"])
            torch.set_num_interop_threads(protocol["compute"]["cpu_threads"])
            report["cpu_threads"] = torch.get_num_threads()
            report["cpu_interop_threads"] = torch.get_num_interop_threads()
            signal.signal(signal.SIGALRM, timeout)
            signal.alarm(protocol["compute"]["wall_limit_seconds"])
            run(protocol, report)
            report["stage"] = "complete"
        except Exception as error:
            report["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            signal.alarm(0)
            report["wall_s"] = time.monotonic() - start
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
