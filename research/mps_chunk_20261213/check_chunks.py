from __future__ import annotations

import json
import os
import runpy
import subprocess
from itertools import accumulate, cycle
from pathlib import Path

import torch

from arithscope.evidence import EvidenceConfig, EvidenceHead
from experiments.streaming_evidence import StreamingEvidence

HERE = Path(__file__).resolve().parent


def inputs(cfg, case):
    n, batch, vocab = case["length"], cfg["batch"], cfg["vocab"]
    gen = torch.Generator().manual_seed(cfg["seed_base"] + n)
    tokens = torch.randint(vocab, (batch, n), generator=gen)
    pos_shape = (n,) if case["positions"] == "shared_repeated" else (batch, n)
    positions = torch.randint(-9, 10, pos_shape, generator=gen)
    positions[..., 1] = positions[..., 0]
    if case["positions"] == "batched_sparse_int64":
        positions[:, ::3] += 1 << 61
        positions[:, 1::3] -= 1 << 61
    mask = torch.rand(tokens.shape, generator=gen) >= cfg["mask_keep_threshold"]
    mask[:, : cfg["masked_prefix"]] = False
    mask[:, n // 3 : n // 3 + 4] = False
    mask[:, cfg["masked_prefix"]] = True
    return tokens, positions, mask


def partition(n, sizes):
    bounds = []
    for stop in accumulate(cycle(sizes)):
        bounds.append(min(n, stop))
        if stop >= n:
            return bounds
    raise AssertionError("empty partition")


def histograms(args, divisors, vocab, endpoints):
    tokens, positions, valid = args
    pos = positions.expand_as(tokens).tolist()
    tok, keep = tokens.tolist(), valid.tolist()
    layout = list(zip(accumulate(divisors, initial=0), divisors))
    hist = [[[0] * vocab for _ in range(sum(divisors))] for _ in tok]
    snapshots = {}
    for i in range(tokens.size(1)):
        for b, row in enumerate(hist):
            if keep[b][i]:
                for start, d in layout:
                    row[start + pos[b][i] % d][tok[b][i]] += 1
        if i + 1 in endpoints:
            snapshots[i + 1] = torch.tensor(hist, dtype=torch.int64)
    return snapshots


def mps_output(output):
    if output.device.type != "mps" or output.dtype != torch.float32:
        raise ValueError("output_device_or_dtype")
    return output.cpu()


def parity(got, ref, atol, rtol):
    got, ref = got.double(), ref.double()
    delta = (got - ref).abs()
    finite = bool(torch.isfinite(got).all() and torch.isfinite(ref).all())
    mismatch = ~(delta <= atol + rtol * ref.abs())
    return {
        "pass": finite and not bool(mismatch.any()),
        "max_abs": delta.max().item() if finite else None,
        "mismatched_values": int(mismatch.sum()),
    }


def stream_chunks(stream, args, bounds, expected):
    state, start = None, 0
    outputs, snapshots = [], []
    histogram_matches = 0
    for stop in bounds:
        output, state = stream(*(x[..., start:stop] for x in args), state=state)
        outputs.append(mps_output(output))
        hist = state.histogram
        if hist.device.type != "mps" or hist.dtype != torch.int64:
            raise ValueError("histogram_device_or_dtype")
        saved = hist.cpu()
        histogram_matches += torch.equal(saved, expected[stop])
        snapshots.append((state, saved))
        start = stop
    return torch.cat(outputs, dim=1), state, {
        "histograms_exact": histogram_matches,
        "histograms_checked": len(bounds),
        "snapshots_unchanged": sum(torch.equal(s.histogram.cpu(), saved) for s, saved in snapshots[:-1]),
        "snapshots_checked": len(bounds) - 1,
    }


def error_code(error):
    message = str(error)
    if "doesn't support float64" in message:
        return "mps_float64_unsupported"
    if "input.numel()" in message or "reduction dim" in message:
        return "empty_reduction"
    if type(error) is ValueError and message in {"output_device_or_dtype", "histogram_device_or_dtype"}:
        return message
    return type(error).__name__


def probe(call, *args):
    try:
        return call(*args)
    except (RuntimeError, TypeError, ValueError, NotImplementedError) as error:
        return {"pass": False, "error": error_code(error)}


def mutate(args, vocab, cut):
    tokens, positions, mask = (x.clone() for x in args)
    tokens[:, cut:] = (tokens[:, cut:] + 1) % vocab
    positions[..., cut:] = 31 - positions[..., cut:]
    positions[..., cut] = -(1 << 61)
    mask[:, cut:] = ~mask[:, cut:]
    return tokens, positions, mask


def compare_perturbation(stream, dense, altered, bounds, hist, queries, base, refs):
    chunked, _, counts = stream_chunks(stream, altered, bounds, hist)
    return {
        **counts,
        "irregular_exact": torch.equal(chunked[:, queries], base[:, queries]),
        "full_stream_exact": torch.equal(mps_output(stream(*altered)[0])[:, queries], refs[1][:, queries]),
        "full_dense_exact": torch.equal(mps_output(dense(*altered))[:, queries], refs[0][:, queries]),
    }


def perturbations(stream, dense, args, irregular, expected, base, refs, cfg):
    tokens, positions, mask = args
    vocab = cfg["vocab"]
    masked = torch.where(mask, tokens, (tokens + 1) % vocab), positions, mask
    cut = tokens.size(1) // 2
    changed = mutate(args, vocab, cut)
    runs = {
        "masked_token": (masked, expected, slice(None)),
        "future_suffix": (changed, histograms(changed, stream.divisors, vocab, set(irregular)), slice(None, cut)),
    }
    out = {}
    for name, (variant, hist, queries) in runs.items():
        altered = tuple(x.to("mps") for x in variant)

        out[name] = probe(compare_perturbation, stream, dense, altered, irregular, hist, queries, base, refs)
    return out


def check_chunks(stream, gpu, plan, expected, refs, atol, rtol, masked_prefix):
    chunked, _, counts = stream_chunks(stream, gpu, plan, expected)
    cpu_dense, full_dense, full_stream = refs
    return {
        **counts,
        "endpoints": plan,
        "vs_cpu": parity(chunked, cpu_dense, atol, rtol),
        "vs_mps_dense": parity(chunked, full_dense, atol, rtol),
        "vs_mps_stream": parity(chunked, full_stream, atol, rtol),
        "bitwise_full_stream": torch.equal(chunked.view(torch.int32), full_stream.view(torch.int32)),
        "masked_prefix_zero": not bool(chunked[:, :masked_prefix].any()),
    }, chunked


def check_case(cfg, checks, case, cpu, dense, stream, row):
    n = case["length"]
    args = inputs(cfg, case)
    gpu = tuple(t.to("mps") for t in args)
    sizes = case["chunk_sizes"]
    bounds = {str(s): partition(n, (s,)) for s in sizes}
    bounds["irregular"] = partition(n, cfg["irregular_cycle"])
    all_endpoints = {n, *(stop for plan in bounds.values() for stop in plan)}
    expected = histograms(args, stream.divisors, cfg["vocab"], all_endpoints)
    cpu_dense = cpu.head(*args)
    cpu_full, cpu_state = cpu(*args)
    row["cpu_stream_vs_dense"] = parity(cpu_full, cpu_dense, checks["cpu_atol"], checks["cpu_rtol"])
    row["cpu_histogram_exact"] = torch.equal(cpu_state.histogram, expected[n])

    atol, rtol = checks["mps_atol"], checks["mps_rtol"]
    full_dense = mps_output(dense(*gpu))
    full_stream, saved_state, full_counts = stream_chunks(stream, gpu, [n], expected)
    row["mps_full"] = {
        **full_counts,
        "dense_vs_cpu": parity(full_dense, cpu_dense, atol, rtol),
        "stream_vs_cpu": parity(full_stream, cpu_dense, atol, rtol),
        "stream_vs_dense": parity(full_stream, full_dense, atol, rtol),
    }

    def empty_resume():
        saved = saved_state.histogram.cpu()
        logits, state = stream(*(x[..., :0] for x in gpu), state=saved_state)
        return {
            "pass": (
                mps_output(logits).shape == (cfg["batch"], 0, cfg["vocab"])
                and torch.equal(state.histogram.cpu(), saved)
                and torch.equal(saved_state.histogram.cpu(), saved)
            )
        }

    row["empty_resume"] = probe(empty_resume)
    row["chunks"] = {}
    refs = (cpu_dense, full_dense, full_stream)
    for name, plan in bounds.items():
        result = probe(check_chunks, stream, gpu, plan, expected, refs, atol, rtol, cfg["masked_prefix"])
        if isinstance(result, dict):
            row["chunks"][name] = result
            continue
        row["chunks"][name], chunked = result
        if name == "irregular":
            row["causal_cut"] = n // 2
            row["perturbations"] = perturbations(
                stream, dense, args, plan, expected, chunked, (full_dense, full_stream), cfg
            )
    return {"pass": True}


@torch.inference_mode()
def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    if not torch.backends.mps.is_available() or any(
        os.environ.get(name, "0") != "0" for name in ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH")
    ):
        raise SystemExit("MPS required with CPU fallback and fast math disabled")
    torch.set_num_threads(protocol["compute"]["cpu_threads"])
    torch.set_num_interop_threads(1)
    cfg = protocol["inputs"]
    vocab = cfg["vocab"]
    head = EvidenceHead(EvidenceConfig(orders=tuple(cfg["orders"])), vocab, vocab).double().eval()
    head.kernel.beta.copy_(torch.tensor(cfg["beta_numerators"], dtype=torch.float64) / cfg["beta_denominator"])
    head.w_out.copy_(torch.eye(vocab))
    cpu = StreamingEvidence(head).eval()
    gpu_head = EvidenceHead(head.cfg, vocab, vocab).float()
    gpu_head.load_state_dict(head.state_dict())
    dense = gpu_head.to("mps").eval()
    previous = runpy.run_path(str(HERE.parent / "mps_evidence_20261213" / "bench_mps.py"))
    stream = previous["MPSStreamingEvidence"](dense).eval()
    report = {
        "suite": protocol["suite"],
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "torch": str(torch.__version__),
        "backend": "mps",
        "divisors": stream.divisors,
        "rows": [],
    }
    for case in cfg["cases"]:
        row = {"length": case["length"], "positions": case["positions"]}
        row["execution"] = probe(check_case, cfg, protocol["checks"], case, cpu, dense, stream, row)
        report["rows"].append(row)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
