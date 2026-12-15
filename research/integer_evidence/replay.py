"""python -m research.integer_evidence.replay [--checkpoints]"""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch

from arithscope.evidence import EvidenceConfig, EvidenceHead
from arithscope.tasks import make_task
from experiments.integer_stream import IntegerEvidence, _native
from experiments.streaming_evidence import StreamingEvidence

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def environment():
    return dict(
        python=platform.python_version(), machine=platform.machine(), os=platform.system(),
        cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Darwin" else platform.processor(),
        torch=torch.__version__, threads=torch.get_num_threads(), device="cpu",
        compiler=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
    )


def error(output, reference, limit):
    torch.testing.assert_close(output.double(), reference.double(), rtol=0, atol=limit)
    return (output.double() - reference.double()).abs().max().item()


def streams(head, modes):
    return {m: IntegerEvidence(head, mode=m) for m in modes}


def checkpoints():
    config = PROTOCOL["checkpoint_diagnostic"]
    rows = []
    for path in sorted((HERE.parents[1] / "checkpoints/e10_evidence").glob("*.pt")):
        blob = torch.load(path, weights_only=True, map_location="cpu")
        spec = blob["spec"]
        if spec["evidence"] != {"kernel": "arith"}:
            continue
        task = make_task(spec["task"]["kind"], **{k: v for k, v in spec["task"].items() if k != "kind"})
        batch = task.sample(1, 1024, torch.Generator().manual_seed(20261215 + spec["seed"]))
        h = EvidenceHead(EvidenceConfig(orders=tuple(spec["orders"])), task.model_vocab, task.model_vocab)
        h.load_state_dict({k.removeprefix("evidence."): v for k, v in blob["state_dict"].items()
                           if k.startswith("evidence.")})
        h.double()
        pos = torch.arange(1024)
        ref = h(batch.tokens, pos)
        errors = {}
        for name, model in streams(h, config["arms"]).items():
            start, state, parts = 0, None, []
            for stop in config["chunk_ends"]:
                out, state = model(batch.tokens[:, start:stop], pos[start:stop], state=state)
                parts.append(out)
                start = stop
            errors[name] = error(torch.cat(parts, dim=1), ref, config["max_absolute"])
        rows.append(dict(run=path.stem, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         input_sha256=batch.digest(), max_abs=errors))
    if len(rows) != config["expected"]:
        raise ValueError(f"expected {config['expected']} arithmetic E10 heads, found {len(rows)}")
    return dict(environment=environment(), rows=rows, worst=max(max(x["max_abs"].values()) for x in rows))


def benchmark():
    cfg = PROTOCOL["benchmark"]
    orders, vocab = tuple(cfg["orders"]), cfg["vocab"]
    start = time.perf_counter_ns()
    _native()
    compile_ns = time.perf_counter_ns() - start
    head = EvidenceHead(EvidenceConfig(orders=orders), vocab, vocab)
    head.w_out.copy_(torch.eye(vocab))
    ref = StreamingEvidence(EvidenceHead(head.cfg, vocab, vocab).double())
    ref.head.load_state_dict(head.state_dict())
    models = {"dense": head}
    setup = {}
    for name in cfg["arms"][1:]:
        start = time.perf_counter_ns()
        models[name] = StreamingEvidence(head) if name == "sorted" else IntegerEvidence(head, mode=name)
        setup[name] = time.perf_counter_ns() - start

    rows, medians = [], {}
    for n in cfg["lengths"]:
        for seed in cfg["seeds"]:
            gen = torch.Generator().manual_seed(seed + n)
            shape = cfg["batch"], n
            inputs = (torch.randint(vocab, shape, generator=gen), torch.randint(-2*n, 2*n+1, shape, generator=gen),
                      torch.rand(shape, generator=gen) >= 0.2)
            target = ref(*inputs)[0]
            errors, states = {}, {}
            for name, model in models.items():
                output = model(*inputs)
                if name != "dense":
                    output, state = output
                    tensor = state.histogram if name == "sorted" else state.counters
                    states[name] = tensor.untyped_storage().nbytes()
                errors[name] = error(output, target, cfg["max_absolute"])
            ns = []
            arms = list(models)
            for i in range(len(arms)):
                timings = {}
                for name in arms[i:] + arms[:i]:
                    model = models[name]
                    start = time.perf_counter_ns()
                    model(*inputs)
                    timings[name] = time.perf_counter_ns() - start
                ns.append(timings)
            rows.append(dict(n=n, seed=seed, max_abs=errors, persistent_bytes=states, times_ns=ns))
        medians[n] = {arm: statistics.median(t[arm] for row in rows if row["n"] == n for t in row["times_ns"])
                      for arm in models}
    return dict(environment=environment(), compile_ns=compile_ns, wrapper_setup_ns=setup,
                median_ns=medians, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        print(json.dumps(checkpoints() if args.checkpoints else benchmark(), indent=2, allow_nan=False))
