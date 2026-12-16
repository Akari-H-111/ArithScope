import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from arithscope.evidence import EvidenceConfig, EvidenceHead
    from experiments.regular_scan import RegularEvidence
    from research.full_transformer.bench import compare, resume_check, train, variants


@unittest.skipUnless(HAS_TORCH, "needs torch")
class RegularScanTests(unittest.TestCase):
    def test_gradients_state_and_shifts(self):
        rng = torch.Generator().manual_seed(321)
        tokens = torch.randint(7, (3, 77), generator=rng)
        keep = tokens > 2
        keep[0] = False
        head = EvidenceHead(EvidenceConfig(), 7, 4).double()
        with torch.no_grad():
            head.w_out.normal_(generator=rng)
            head.kernel.beta.normal_(generator=rng)
        scan = RegularEvidence(head)
        for start in (-(2**62) + 1, -19, 2**62 - 78):
            pos = torch.arange(77) + start
            reference = head(tokens, pos, keep)
            parts, state, begin = [], None, 0
            for stop in (0, 7, 17, 17, 63, 77):
                part, state = scan(tokens[:, begin:stop], pos[begin:stop], keep[:, begin:stop], state=state)
                parts.append(part)
                begin = stop
            output = torch.cat(parts, 1)
            torch.testing.assert_close(reference, output, rtol=0, atol=1e-11)
            self.assertEqual(state[1].shape, (3, 80, 7))
            params = tuple(head.parameters())
            torch.testing.assert_close(torch.autograd.grad(reference.sum(), params),
                                       torch.autograd.grad(output.sum(), params), rtol=0, atol=1e-9)
        for invalid in (torch.arange(77)*2, torch.zeros(77, dtype=torch.long), torch.arange(77).flip(0)):
            with self.assertRaises(ValueError):
                scan(tokens, invalid, keep)

    def test_complete_decoder(self):
        model, _ = train((2, 64, 4), 117, "cpu", steps=2)
        with torch.inference_mode():
            arms = variants(model)
            x = torch.arange(128)[None] % 16
            self.assertEqual(resume_check(arms, x), 10240)
            compare(arms, x)
            for arm in arms.values():
                before = arm(x, backend="sdpa")
                after = arm(torch.cat((x[:, :71], (x[:, 71:] + 3) % 16), 1), backend="sdpa")
                torch.testing.assert_close(before[:, :71], after[:, :71], atol=1e-6, rtol=0)
