REVISION = "838d2e59c3303f8a006f4f241b1e654c0bfc2dae"
PINS = {
    "arithscope/arith.py": "02fd357820b7d516eddc612fa97e4de6935bbcde1f9f8895292a85badc8b3ac6",
    "arithscope/bias.py": "3a6875dee41739f9bf3e34e28e6f5247ea5899dd22bcb63f3d87c0ceb9211b54",
    "arithscope/evidence.py": "7f850d9205d8097e9a96f10706c7d84998d03dcc63789cc9dc73054680f01d11",
    "experiments/streaming_evidence.py": "8fe9fefaa778c72e6fb971f2473165aa6dea49c25d23901564e3729f29fef0de",
}
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import torch

folder = Path(tempfile.mkdtemp())
sys.path.insert(0, str(folder))
for f, digest in PINS.items():
    with urllib.request.urlopen(
        f"https://raw.githubusercontent.com/Akari-H-111/ArithScope/{REVISION}/{f}", timeout=15
    ) as resp:
        data = resp.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f)
    p = folder / f
    p.parent.mkdir(exist_ok=True)
    (p.parent / "__init__.py").touch()
    p.write_bytes(data)

from experiments.streaming_evidence import StreamingEvidence
from arithscope.evidence import EvidenceHead, EvidenceConfig


def evaluate(device):
    torch.manual_seed(13131)
    torch.backends.cuda.matmul.allow_tf32 = False
    h = EvidenceHead(EvidenceConfig(), 16, 16).double().to(device)
    s = StreamingEvidence(h)
    with torch.no_grad():
        h.w_out.copy_(torch.eye(16, device=device))
        h.kernel.beta.copy_(torch.arange(1, 17, device=device) / 16)
    t = torch.arange(513, device=device)
    pos = (2**62 - 1 - t % 23) * (1 - 2 * (t % 2))
    tokens = ((t * 17 + t // 5) % 16)[None]
    mask = (t % 7 != 3)[None]
    ref = h(tokens, pos, mask)
    a, state = s(tokens[:, :211], pos[:211], mask[:, :211])
    saved = state.histogram.clone()
    b, end = s(tokens[:, 211:], pos[211:], mask[:, 211:], state=state)
    y = torch.cat((a, b), dim=1)
    torch.testing.assert_close(y, ref, rtol=0, atol=1e-10)
    grad = lambda v: torch.autograd.grad(v.square().mean(), (h.kernel.beta, h.w_out))
    errors = []
    for got, want in zip(grad(y), grad(ref)):
        torch.testing.assert_close(got, want, rtol=0, atol=1e-9)
        errors.append(float((got - want).abs().max()))
    assert torch.equal(state.histogram, saved)
    log = {
        "revision": REVISION,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__),
        "error": float((y - ref).detach().abs().max()),
        "gradient_errors": errors,
        "snapshot_bytes": end.histogram.nbytes,
    }
    with torch.no_grad():
        h = EvidenceHead(EvidenceConfig(orders=(1, 2, 4, 8)), 7, 7).double().to(device)
        h.kernel.beta.copy_(torch.tensor([1, 1, 2, 4], device=device))
        s = StreamingEvidence(h)
        p = torch.arange(131073, device=device)
        x = (p % 7)[None]
        ok = (p % 11 < 4)[None]
        out, st = s.counts(x, p, ok)
        votes = torch.nn.functional.one_hot(x, 7) * ok.unsqueeze(-1)
        for r in range(8):
            torch.testing.assert_close(out[:, r::8], 8 * votes[:, r::8].cumsum(1).double(), rtol=0, atol=0)
        log.update(exact_tokens=len(p), comb_bytes=st.histogram.nbytes)
    print("EVIDENCE_PASS", json.dumps(log, allow_nan=False))


evaluate("cuda")
