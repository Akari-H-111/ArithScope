"""One full-sequence forward per call, with fresh streaming state."""

import hashlib
import json
import signal
import sys
import time
import urllib.request
from types import ModuleType

REVISION = "838d2e59c3303f8a006f4f241b1e654c0bfc2dae"
PINS = {
    "arithscope/arith.py": "02fd357820b7d516eddc612fa97e4de6935bbcde1f9f8895292a85badc8b3ac6",
    "arithscope/bias.py": "3a6875dee41739f9bf3e34e28e6f5247ea5899dd22bcb63f3d87c0ceb9211b54",
    "arithscope/evidence.py": "7f850d9205d8097e9a96f10706c7d84998d03dcc63789cc9dc73054680f01d11",
    "experiments/streaming_evidence.py": "8fe9fefaa778c72e6fb971f2473165aa6dea49c25d23901564e3729f29fef0de",
}
BASE = f"https://raw.githubusercontent.com/Akari-H-111/ArithScope/{REVISION}/"
LENGTHS = (128, 512, 2048, 4096, 8192)
SEED, VOCAB = 13131, 16
WARMUPS, PAIRS = 2, 10
ATOL, RTOL = 1e-5, 1e-5


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def load_models():
    opener = urllib.request.build_opener(NoRedirect)
    sources = {}
    for path, digest in PINS.items():
        with opener.open(BASE + path, timeout=10) as response:
            data = response.read(1 << 20)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {path}")
        sources[path] = data

    # Bind the verified modules even if the notebook has imported another checkout.
    package = ModuleType("arithscope")
    package.__path__ = []
    modules = {"arithscope": package}
    for path in sources:
        name = path.removesuffix(".py").replace("/", ".")
        modules[name] = ModuleType(name)
    saved = {name: sys.modules[name] for name in modules if name in sys.modules}
    try:
        sys.modules.update(modules)
        for path, data in sources.items():
            name = path.removesuffix(".py").replace("/", ".")
            module = modules[name]
            module.__package__ = name.rpartition(".")[0]
            exec(compile(data, BASE + path, "exec", dont_inherit=True), vars(module))
            if module.__package__ == "arithscope":
                setattr(package, name.split(".")[1], module)
        return package.evidence, modules["experiments.streaming_evidence"].StreamingEvidence
    finally:
        for name in modules:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def inputs(torch, n, device):
    gen = torch.Generator(device="cpu").manual_seed(SEED + n)
    tokens = torch.randint(VOCAB, (1, n), generator=gen, device="cpu")
    positions = torch.randperm(n, generator=gen, device="cpu")
    mask = torch.rand((1, n), generator=gen, dtype=torch.float32, device="cpu") >= 0.2
    return tokens.to(device), positions.to(device), mask.to(device)


def check(torch, head, stream, args):
    dense = head(*args)
    actual, _ = stream(*args)
    if dense.dtype != torch.float32 or not torch.isfinite(dense).all() or not dense.any():
        raise ValueError("invalid FP32 reference")
    torch.testing.assert_close(actual, dense, atol=ATOL, rtol=RTOL)
    return (actual - dense).abs().max().item()


def measure(cuda, model, args):
    start = cuda.Event(enable_timing=True)
    end = cuda.Event(enable_timing=True)
    cuda.synchronize()
    baseline = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    start.record()
    output = model(*args)
    end.record()
    cuda.synchronize()
    peak = cuda.max_memory_allocated() - baseline
    del output
    return start.elapsed_time(end), peak


def benchmark(torch, device, lengths, timer):
    evidence, streaming = load_models()
    head = evidence.EvidenceHead(evidence.EvidenceConfig(), VOCAB, VOCAB).to(device).eval()
    head.w_out.copy_(torch.eye(VOCAB, device=device, dtype=torch.float32))
    stream = streaming(head).eval()
    models = {"dense": head, "stream": stream}
    rows = []
    for n in lengths:
        args = inputs(torch, n, device)
        row = {"n": n, "max_abs": check(torch, head, stream, args)}
        for name in models:
            row[name] = {"ms": [], "peak_bytes": 0}
        for i in range(-WARMUPS, PAIRS):
            for name in (reversed(models) if i % 2 else models):
                if i < 0:
                    models[name](*args)
                    continue
                ms, peak = timer(torch.cuda, models[name], args)
                row[name]["ms"].append(ms)
                row[name]["peak_bytes"] = max(row[name]["peak_bytes"], peak)
        rows.append(row)
    return {
        "revision": REVISION, "seed_plus_n": SEED, "batch": 1, "vocab": VOCAB,
        "orders": head.kernel.orders, "dtype": str(head.w_out.dtype),
        "atol": ATOL, "rtol": RTOL, "warmups": WARMUPS, "pairs": PAIRS,
        "first": ["dense", "stream"] * (PAIRS // 2), "rows": rows,
    }


def timeout(*_):
    raise TimeoutError("CUDA benchmark exceeded 160 seconds")


def main():
    started = time.monotonic()
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("existing process timer")
    handler = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 160)
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        device = torch.cuda.current_stream().device
        threads = torch.get_num_threads()
        precision = torch.get_float32_matmul_precision()
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        dtype = torch.get_default_dtype()
        try:
            torch.set_num_threads(1)
            torch.set_default_dtype(torch.float32)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
                raise RuntimeError("TF32 enabled")
            with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                report = benchmark(torch, device, LENGTHS, measure)
            report.update(device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                          cuda=torch.version.cuda, tf32=False, threads=torch.get_num_threads())
        finally:
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
            torch.set_float32_matmul_precision(precision)
            torch.set_default_dtype(dtype)
            torch.set_num_threads(threads)
        report["wall_s"] = round(time.monotonic() - started, 3)
        print("ARITH_BENCH", json.dumps(report, separators=(",", ":"), allow_nan=False), flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)


if __name__ == "__main__":
    main()
