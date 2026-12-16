"""Run from the source root with python -m research.full_transformer.bench."""
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from arithscope import ModelConfig, PositionConfig, TinyDecoder
from arithscope.evidence import EvidenceConfig
from arithscope.tasks import PeriodicDenoising
from experiments.regular_scan import HybridAttention, MomentHead, RegularEvidence
from experiments.streaming_evidence import StreamingEvidence
from research.integer_evidence.minimax import verify

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "protocol.json").read_text())
CERT = json.loads((HERE.parent / "integer_evidence/minimax.json").read_text())


class Readout(nn.Module):
    def __init__(self, scan):
        super().__init__()
        self.scan = scan

    def forward(self, *args):
        return self.scan(*args)[0]


def train(shape, seed, device, steps=32):
    torch.manual_seed(seed)
    layers, width, heads = shape
    cfg = ModelConfig(16, d_model=width, num_layers=layers, num_heads=heads, d_ff=width * 4,
                      pos=PositionConfig.from_name("rope"), evidence=EvidenceConfig())
    model = TinyDecoder(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(10000 + seed)
    for _ in range(steps):
        batch = PeriodicDenoising((13,)).sample(8, 64, rng)
        opt.zero_grad(set_to_none=True)
        logits = model(batch.tokens.to(device), backend="sdpa")
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.to(device).flatten())
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss) or not model.evidence.w_out.abs().max() > 0:
        raise ArithmeticError("training failed")
    return model.eval(), loss.item()


def variants(model):
    variants = {"dense": model}
    for name in CFG["arms"]:
        if name == "dense":
            continue
        arm = copy.deepcopy(model)
        if name in ("regular", "sorted"):
            scan = RegularEvidence if name == "regular" else StreamingEvidence
            arm.evidence = Readout(scan(arm.evidence))
        else:
            arm.evidence = None
            if name != "backbone":
                layer = arm.blocks[-1]
                moment = MomentHead(CERT, name).to(model.head.weight.device)
                layer.attn = HybridAttention(layer.attn, moment)
        variants[name] = arm.eval()
    return variants


def compare(arms, tokens):
    values = {}
    heads = {}

    def capture(name):
        def save(module, inputs, out):
            heads[name] = out
        return save

    for name, arm in arms.items():
        hook = None
        if name in ("target", "surrogate", "minimax"):
            hook = arm.blocks[-1].attn.moment.register_forward_hook(capture(name))
        try:
            values[name] = arm(tokens, backend="sdpa")
        finally:
            if hook:
                hook.remove()
    for x in list(values.values()) + list(heads.values()):
        if x.device != tokens.device or not torch.isfinite(x).all():
            raise ArithmeticError("nonfinite or wrong device")
    errors = {}
    for name, ref in (("regular", "dense"), ("sorted", "dense"), ("minimax", "surrogate")):
        limit = CFG["surrogate_logit_atol" if name == "minimax" else "count_logit_atol"]
        torch.testing.assert_close(values[name], values[ref], rtol=0, atol=limit)
        errors[name] = (values[name] - values[ref]).abs().max().item()
    torch.testing.assert_close(heads["minimax"], heads["surrogate"], rtol=0, atol=1e-9)
    e = (heads["minimax"] - heads["target"]).norm(dim=-1).max().item()
    if e > arms["minimax"].blocks[-1].attn.moment.bound + CFG["head_norm_slack"]:
        raise ArithmeticError("head bound")
    return dict(errors=errors, head_l2=e,
                logit_shift=(values["minimax"] - values["target"]).abs().max().item(),
                changed=int((values["minimax"].argmax(-1) != values["target"].argmax(-1)).sum()))


def resume_check(arms, tokens):
    scan = arms["regular"].evidence.scan
    x = tokens[:, :117]
    p = torch.arange(len(x[0]), device=x.device) - 71
    mask = (p % 7 != 0)[None]
    full, state = scan.counts(x, p, mask)
    ref = arms["dense"].evidence.counts(x, p, mask)
    torch.testing.assert_close(full, ref, rtol=0, atol=2e-5)
    parts, carry, start = [], None, 0
    for end in [1, 37, 37, x.size(1)]:
        y, carry = scan.counts(x[:, start:end], p[start:end], mask[:, start:end], state=carry)
        parts.append(y)
        start = end
    if not torch.equal(torch.cat(parts, 1), full) or not torch.equal(carry[1], state[1]) or state[1].size(1) != 80:
        raise ArithmeticError("resume")
    return state[1].numel() * state[1].element_size()


def timings(arms, tokens):
    names = CFG["arms"]
    for _ in range(2):
        for name in names:
            arms[name](tokens, backend="sdpa")
    torch.cuda.synchronize()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rows = []
    for i in range(len(names)):
        group = {}
        for name in names[i:] + names[:i]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter_ns()
            begin.record()
            output = arms[name](tokens, backend="sdpa")
            end.record()
            end.synchronize()
            wall = time.perf_counter_ns() - start
            peak = torch.cuda.max_memory_allocated() - base
            group[name] = [round(begin.elapsed_time(end), 6), wall, peak]
            del output
        rows.append(group)
    return rows


def run():
    verify(CERT)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, torch=str(torch.__version__),
                  python=platform.python_version(), revision="c280f69d7b6faa985383bf5591afe91a77466b37",
                  protocol=CFG, metrics=["event_ms", "wall_ns", "extra_peak_bytes"], runs=[])
    for shape in CFG["shapes"]:
        for seed in CFG["seeds"]:
            model, loss = train(shape, seed, "cuda")
            digest = hashlib.sha256()
            for x in model.parameters():
                digest.update(x.detach().cpu().contiguous().numpy().tobytes())
            with torch.inference_mode():
                arms = variants(model)
                for n in CFG["lengths"]:
                    batch = PeriodicDenoising((13,)).sample(1, n, torch.Generator().manual_seed(100000 + n + seed))
                    tokens = batch.tokens.cuda()
                    row = dict(shape=shape, seed=seed, n=n, loss=loss, weights=digest.hexdigest(),
                               inputs=batch.digest(), **compare(arms, tokens))
                    row["state_bytes"] = resume_check(arms, tokens)
                    row["times"] = timings(arms, tokens)
                    report["runs"].append(row)
                    print("PASS", shape, seed, n, flush=True)
                del arms
            del model
    return report


if __name__ == "__main__":
    data = json.dumps(run(), allow_nan=False, separators=(",", ":")).encode()
    name = "arithscope-full-20261215.json"
    Path(name).write_bytes(data)
    print("FULL_PASS", hashlib.sha256(data).hexdigest(), len(data), flush=True)
    import base64
    import zlib
    print("FULL_EXPORT", base64.b64encode(zlib.compress(data, 9)).decode(), flush=True)
    from google.colab import files
    files.download(name)
