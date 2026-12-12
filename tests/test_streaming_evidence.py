import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from arithscope import arith
    from arithscope.bias import POSITION_LIMIT
    from arithscope.evidence import EvidenceConfig, EvidenceHead
    from experiments.streaming_evidence import EvidenceState, StreamingEvidence, state_sizes


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class StreamingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(413)
        self.tokens = torch.randint(7, (3, 39), generator=self.gen)
        self.valid = torch.rand(3, 39, generator=self.gen) > 0.4
        self.valid[0] = False
        self.pos = torch.randint(-11, 12, (3, 39), generator=self.gen)

    def stream(self, orders=(12, 5, 8, 1, 13), dtype=None):
        head = EvidenceHead(EvidenceConfig(orders=orders), 7, 4).to(dtype=dtype or torch.float64)
        with torch.no_grad():
            for p in head.parameters():
                p.normal_(generator=self.gen)
        return StreamingEvidence(head)

    def test_random_counts_logits_and_parameter_gradients(self):
        for dtype, atol in ((torch.float32, 5e-5), (torch.float64, 1e-11)):
            for orders in ((1,), (8, 12, 25), tuple(range(1, 17))):
                stream = self.stream(orders, dtype)
                for pos, mask in ((self.pos, self.valid), (self.pos[1].int(), None)):
                    args = self.tokens, pos, mask
                    counts, _ = stream.counts(*args)
                    logits, _ = stream(*args)
                    expected = stream.head(*args)
                    torch.testing.assert_close(counts, stream.head.counts(*args), rtol=0, atol=atol)
                    torch.testing.assert_close(logits, expected, rtol=0, atol=atol)
                    params = tuple(stream.head.parameters())
                    probe = torch.randn(expected.shape, dtype=dtype, generator=self.gen)
                    got = torch.autograd.grad(logits, params, probe)
                    ref = torch.autograd.grad(expected, params, probe)
                    torch.testing.assert_close(got, ref, rtol=0, atol=atol)

    def test_resumed_logits_and_gradients_against_explicit_causal_matrix(self):
        stream = self.stream((25, 8, 6, 13, 1))
        head = stream.head
        n, cut = 97, 31
        t = torch.arange(n)
        top = POSITION_LIMIT - 1
        p = torch.tensor([top, -top, top - 1, -top + 1, 0, -7, 0])[t % 7]
        pos = torch.stack([p, p.flip(0), p.roll(3), -p, p * 0])
        valid = torch.stack([t < 0, t < cut, t == n - 1, (t % 3 == 0) & (t != cut), t % 2 == 1])
        tokens = torch.randint(7, pos.shape, generator=self.gen)
        _, snapshot = stream.counts(tokens[:, :cut], pos[:, :cut], valid[:, :cut])
        saved = snapshot.histogram.clone()
        args = tokens[:, cut:], pos[:, cut:], valid[:, cut:]
        counts, state = stream.counts(*args, state=snapshot)
        logits, other = stream(*args, state=snapshot)
        self.assertTrue(torch.equal(saved, snapshot.histogram))
        self.assertTrue(torch.equal(state.histogram, other.histogram))
        self.assertTrue(torch.equal(saved[:2], state.histogram[:2]))

        delta = pos[:, cut:, None] - pos[:, None, :]
        visible = (t[None, :] <= t[cut:, None]) & valid[:, None, :]
        kernel = head.kernel
        dense = sum(
            beta * beta.new_tensor([float(k) for k in arith.kernel_table(m)])[delta % m]
            for beta, m in zip(kernel.beta, kernel.orders)
        )
        expected = dense.masked_fill(~visible, 0) @ torch.nn.functional.one_hot(tokens, 7).double()
        expected_logits = expected @ head.w_out.t()
        torch.testing.assert_close(counts, expected, rtol=0, atol=1e-11)
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=1e-11)
        probe = torch.randn(logits.shape, dtype=logits.dtype, generator=self.gen)
        params = kernel.beta, head.w_out
        torch.testing.assert_close(
            torch.autograd.grad(logits, params, probe),
            torch.autograd.grad(expected_logits, params, probe),
            rtol=0,
            atol=1e-10,
        )

    def test_long_chunk_comb_and_exact_histogram(self):
        stream = self.stream((1, 2, 4, 8))
        t = torch.arange(32769)
        pos = (POSITION_LIMIT - 1 - (t * 13 % 37)) * (1 - 2 * (t % 2))
        tokens = (t % 7).unsqueeze(0)
        valid = ((t % 11 < 4) & (t % 8 != 3)).unsqueeze(0)
        with torch.no_grad():
            stream.head.kernel.beta.copy_(torch.tensor([1, 1, 2, 4]))
            counts, state = stream.counts(tokens, pos, valid)
        votes = torch.nn.functional.one_hot(tokens, 7) * valid.unsqueeze(-1)
        for r in range(8):
            match = pos % 8 == r
            expected = 8 * votes[:, match].cumsum(1)
            self.assertTrue(torch.equal(counts[:, match], expected.double()))
        bins = torch.cat([
            torch.bincount(((pos % d) * 7 + tokens)[valid], minlength=d * 7).view(d, 7)
            for d in state.divisors
        ])
        self.assertTrue(torch.equal(state.histogram[0], bins))

    def test_exact_integer_oracle_extreme_positions_and_masked_queries(self):
        top = POSITION_LIMIT - 1
        pos = torch.tensor([top, -top, top, top - 1, -top + 1, 0, -top, 0, 0])
        tokens = torch.tensor([[2, 0, 1, 2, 1, 3, 4, 4, 2]])
        valid = torch.tensor([[False, True, False, True, True, True, False, True, False]])
        orders = (1, 4, 6, 7, 9, 15, 25)
        signs = [(-1) ** k * (k + 1) for k in range(len(orders))]
        stream = self.stream(orders)
        with torch.no_grad():
            stream.head.kernel.beta.copy_(torch.tensor([s * arith.euler_phi(m) for s, m in zip(signs, orders)]))
        expected = torch.zeros(1, pos.numel(), 7, dtype=torch.double)
        for i, p in enumerate(pos.tolist()):
            for j in range(i + 1):
                if valid[0, j]:
                    delta = p - int(pos[j])
                    expected[0, i, tokens[0, j]] += sum(
                        s * arith.ramanujan_sum_closed(m, delta) for s, m in zip(signs, orders)
                    )
        counts, state = stream.counts(tokens, pos, valid)
        self.assertTrue(torch.equal(counts, expected))
        torch.testing.assert_close(counts, stream.head.counts(tokens, pos, valid), rtol=0, atol=1e-12)
        changed, other = stream.counts(tokens.masked_fill(~valid, 6), pos, valid)
        self.assertTrue(torch.equal(counts, changed))
        self.assertTrue(torch.equal(state.histogram, other.histogram))

    def test_chunks_single_steps_and_empty_chunks(self):
        stream = self.stream()
        full, final = stream.counts(self.tokens, self.pos, self.valid)
        for stops in ([0, 1, 13, 13, 28, 39], range(1, 40)):
            state, start, parts = None, 0, []
            for stop in stops:
                args = [x[:, start:stop] for x in (self.tokens, self.pos, self.valid)]
                output, state = stream.counts(*args, state=state)
                parts.append(output)
                start = stop
            self.assertTrue(torch.equal(torch.cat(parts, 1), full))
            self.assertTrue(torch.equal(state.histogram, final.histogram))
            self.assertEqual(state.histogram.dtype, torch.int64)
            self.assertIsNone(state.histogram.grad_fn)

    def test_restore_noncontiguous_histogram_and_check_each_bin(self):
        stream = self.stream((4, 12))
        _, state = stream.counts(self.tokens[:, :3], self.pos[:, :3], self.valid[:, :3])
        self.assertEqual(state.divisors, (2, 4, 6, 12))
        h = state.histogram.transpose(1, 2).contiguous().transpose(1, 2)
        self.assertFalse(h.is_contiguous())
        restored = EvidenceState(state.divisors, h)
        _, final = stream.counts(self.tokens[:, 3:], self.pos[:, 3:], self.valid[:, 3:], state=restored)
        expected = torch.zeros_like(final.histogram)
        for b, i in self.valid.nonzero().tolist():
            start = 0
            for d in final.divisors:
                expected[b, start + int(self.pos[b, i]) % d, self.tokens[b, i]] += 1
                start += d
        self.assertTrue(torch.equal(expected, final.histogram))
        self.assertTrue(torch.equal(state.histogram, restored.histogram))

    def test_forked_snapshots_and_index_causality(self):
        stream = self.stream()
        cut = 17
        prefix, state = stream(self.tokens[:, :cut], self.pos[:, :cut], self.valid[:, :cut])
        saved = state.histogram.clone()
        branches = []
        for flip in (False, True):
            x, p, v = (a.clone() for a in (self.tokens, self.pos, self.valid))
            if flip:
                x[:, cut:] = (x[:, cut:] + 1) % 7
                p[:, cut:] = -POSITION_LIMIT + 1
                v[:, cut:] = ~v[:, cut:]
            tail, child = stream(x[:, cut:], p[:, cut:], v[:, cut:], state=state)
            branches.append(child)
            self.assertTrue(torch.equal(state.histogram, saved))
            torch.testing.assert_close(torch.cat([prefix, tail], 1), stream.head(x, p, v), rtol=0, atol=1e-11)
            full, _ = stream.counts(x, p, v)
            if not flip:
                before = full[:, :cut]
            else:
                self.assertTrue(torch.equal(before, full[:, :cut]))
        second = branches[1].histogram.clone()
        branches[0].histogram.zero_()
        self.assertTrue(torch.equal(branches[1].histogram, second))
        self.assertTrue(torch.equal(state.histogram, saved))

    def test_current_beta_reweights_prefix_and_shift_is_exact(self):
        stream = self.stream()
        _, state = stream.counts(self.tokens[:, :-1], self.pos[:, :-1])
        with torch.no_grad():
            stream.head.kernel.beta.neg_()
        last, _ = stream.counts(self.tokens[:, -1:], self.pos[:, -1:], state=state)
        ref = stream.head.counts(self.tokens, self.pos)
        torch.testing.assert_close(last, ref[:, -1:], rtol=0, atol=1e-12)
        base, _ = stream.counts(self.tokens, self.pos)
        for shift in (POSITION_LIMIT - 12, -POSITION_LIMIT + 12):
            shifted, _ = stream.counts(self.tokens, self.pos + shift)
            self.assertTrue(torch.equal(base, shifted))

    def test_state_storage_vs_retained_inputs(self):
        rows = list(state_sizes())
        self.assertEqual([n for n, _, _ in rows], [1, 128, 1024, 8192])
        for n, histogram, inputs in rows:
            self.assertEqual(histogram, 8 * 16 * sum(range(1, 17)))
            self.assertEqual(inputs, (8 + 8 + 1) * n)

    def test_rejects_invalid_inputs_and_mismatched_layouts(self):
        with self.assertRaises(ValueError):
            StreamingEvidence(EvidenceHead(EvidenceConfig("uniform"), 7, 4))
        stream = self.stream((4,))
        with self.assertRaises(TypeError):
            stream(self.tokens, self.pos.float())
        for value in (-2**63, -POSITION_LIMIT, POSITION_LIMIT):
            with self.assertRaises(ValueError):
                stream(self.tokens, self.pos.fill_(value))
        pos = torch.arange(39)
        for bad in (-1, 7):
            with self.assertRaises(ValueError):
                stream(torch.full_like(self.tokens, bad), pos)
        with self.assertRaises(ValueError):
            stream(self.tokens, pos, self.valid[0])
        _, state = stream(self.tokens, pos)
        with self.assertRaises(ValueError):
            stream(self.tokens[:1], pos, state=state)
        with self.assertRaises(ValueError):
            self.stream((5,))(self.tokens, pos, state=state)  # same width, different divisors
