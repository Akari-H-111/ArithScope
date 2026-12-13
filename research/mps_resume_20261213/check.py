import json
import os
from pathlib import Path

import torch

from arithscope.evidence import EvidenceConfig, EvidenceHead
from experiments.streaming_evidence import EvidenceState
from research.mps_chunk_20261213.check_chunks import inputs
from research.mps_evidence_20261213.bench_mps import MPSStreamingEvidence

from .resume import Resumable


@torch.inference_mode()
def main():
    if not __debug__ or any(os.environ.get(k) != "0" for k in ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH")):
        raise RuntimeError("enable assertions and disable fallback and fast math")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = json.loads((Path(__file__).resolve().parents[1] / "mps_chunk_20261213/protocol.json").read_bytes())["inputs"]
    v = cfg["vocab"]
    head = EvidenceHead(EvidenceConfig(orders=tuple(cfg["orders"])), v, v).float().eval()
    head.kernel.beta.copy_(torch.tensor(cfg["beta_numerators"]) / cfg["beta_denominator"])
    head.w_out.copy_(torch.eye(v))
    head = head.to("mps")
    stream = Resumable(head).eval()
    reference = MPSStreamingEvidence(head).eval()
    rows = []
    for case in cfg["cases"]:
        args = tuple(a.to("mps") for a in inputs(cfg, case))
        n = case["length"]
        y, target = reference(*args)
        state = None
        out = []
        for a, b in [(0, 0), (0, n // 2), (n // 2, n // 2), (n // 2, n), (n, n)]:
            old = state
            saved = None if old is None else old.histogram.clone()
            chunk, state = stream(*(x[..., a:b] for x in args), state=old)
            assert chunk.shape == (cfg["batch"], b - a, v)
            assert chunk.device.type == "mps" and chunk.dtype == torch.float32
            if old is not None:
                assert old.histogram.data_ptr() != state.histogram.data_ptr()
                assert torch.equal(saved, old.histogram)
                if a == b:
                    assert torch.equal(saved, state.histogram)
            if b > a:
                out.append(chunk)
        assert torch.equal(torch.cat(out, dim=1).cpu().view(torch.int32), y.cpu().view(torch.int32))
        assert torch.equal(state.histogram, target.histogram)
        t, p, m = (x[..., :0] for x in args)
        for bad, st in [(args[1], state), (p, EvidenceState((), state.histogram))]:
            try:
                stream(t, bad, m, state=st)
            except ValueError:
                continue
            raise AssertionError("invalid input accepted")
        rows.append({"length": n, "empty_chunks": 3, "invalid_rejected": 2, "bitwise": True, "state_exact": True})
    print(json.dumps({"backend": "mps", "torch": str(torch.__version__), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
