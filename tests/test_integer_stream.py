import shutil
import unittest
from importlib.util import find_spec

HAS_NATIVE = find_spec("torch") is not None and shutil.which("cc") is not None
if HAS_NATIVE:
    import torch

    from arithscope.evidence import EvidenceConfig, EvidenceHead
    from experiments.integer_basis import compile_basis
    from experiments.integer_stream import IntegerEvidence, IntegerState


@unittest.skipUnless(HAS_NATIVE, "needs torch and a C11 compiler")
class IntegerStreamTest(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(97)
        top = 2**62 - 1
        self.x = torch.randint(5, (3, 47), generator=self.rng)
        p = torch.tensor([top, -top, top - 1, -top + 1, 0, -3, -3, 14])[torch.arange(47) % 8]
        self.p = torch.stack([p, p.flip(0), p * 0])
        self.v = torch.rand(self.x.shape, generator=self.rng) < 0.67
        self.v[0] = False

    def _head(self, orders=tuple(range(16, 0, -1))):
        head = EvidenceHead(EvidenceConfig(orders=orders), 5, 3).double()
        with torch.no_grad():
            head.w_out.normal_(generator=self.rng)
            head.kernel.beta.normal_(generator=self.rng)
        return head

    def test_branches_gradients_and_counters(self):
        for orders, modes in ((tuple(range(16, 0, -1)), ("divisor", "mixed", "expanded", "path")),
                              ((12, 3, 25, 1, 8), ("path", "auto", "divisor"))):
            h = self._head(orders)
            ref = h(self.x, self.p, self.v)
            probe = torch.randn(ref.shape, generator=self.rng, dtype=ref.dtype)
            params = tuple(h.parameters())
            grad = torch.autograd.grad(ref, params, probe)
            for mode in modes:
                model = IntegerEvidence(h, mode=mode)
                parts, state, start = [], None, 0
                for end in (0, 1, 3, 3, 17, 47, 47):
                    tail = [a[:, start:end] for a in (self.x, self.p, self.v)]
                    saved = None if state is None else state.counters.clone()
                    output, updated = model(*tail, state=state)
                    if state is not None:
                        self.assertTrue(torch.equal(saved, state.counters))
                        self.assertNotEqual(state.counters.data_ptr(), updated.counters.data_ptr())
                    parts.append(output)
                    state, start = updated, end
                y = torch.cat(parts, dim=1)
                torch.testing.assert_close(y, ref, rtol=0, atol=1e-11)
                torch.testing.assert_close(torch.autograd.grad(y, params, probe), grad, rtol=0, atol=1e-10)
                if mode != "divisor":
                    basis = compile_basis(orders, mode=state.layout[0])
                    expected = torch.zeros_like(state.counters)
                    for b, i in self.v.nonzero().tolist():
                        for j, v in basis.encode(int(self.p[b, i])):
                            expected[b, j, self.x[b, i]] += v
                    self.assertTrue(torch.equal(expected, state.counters))
                with torch.no_grad():
                    z, s = model(self.x, self.p, self.v)
                    torch.testing.assert_close(z, ref, rtol=0, atol=1e-11)
                    self.assertTrue(torch.equal(s.counters, state.counters))

    def test_shared_int32_positions_resume_and_reweight(self):
        with torch.no_grad():
            h = self._head()
            a, b = (IntegerEvidence(h, mode=m) for m in ("mixed", "expanded"))
            pos = torch.arange(-50, 44, 2, dtype=torch.int32).flip(0)
            for before, after in ((a, b), (b, a)):
                _, state = before(self.x[:, :23], pos[:23])
                view = state.counters.transpose(1, 2).contiguous().transpose(1, 2)
                h.kernel.beta.neg_()
                y, end = after(self.x[:, 23:], pos[23:], state=IntegerState(state.layout, view))
                torch.testing.assert_close(y, h(self.x, pos)[:, 23:], rtol=0, atol=1e-11)
                self.assertEqual(end.counters.untyped_storage().nbytes(), 3 * 5 * 80 * 8)

    def test_cpu_buffers_are_independent_of_default_device(self):
        head = self._head()
        reference = head(self.x, self.p)
        with torch.device("meta"), torch.no_grad():
            for mode in ("expanded", "mixed", "path", "divisor"):
                model = IntegerEvidence(head, mode=mode)
                y, state = model(self.x, self.p)
                self.assertEqual(state.counters.device.type, "cpu")
                torch.testing.assert_close(y, reference, rtol=0, atol=1e-11)

    def test_reject_before_native_call(self):
        h = self._head()
        a = IntegerEvidence(h)
        _, state = a(self.x, self.p)
        for x, p in ((self.x - 5, self.p), (self.x, self.p + 1), (self.x, self.p[:, :1])):
            with self.assertRaises(ValueError):
                a(x, p)
        with self.assertRaises(ValueError):
            IntegerEvidence(h, mode="path")(self.x, self.p, state=state)
        with self.assertRaises(ValueError):
            IntegerEvidence(self._head((3, 4)), mode="mixed")
        with self.assertRaises(ValueError):
            a(self.x, self.p, state=IntegerState(state.layout, state.counters.float()))
        for value in (-2**63, 2**63 - 1):
            state.counters.fill_(value)
            with self.assertRaises(OverflowError):
                a(self.x, self.p, state=state)
