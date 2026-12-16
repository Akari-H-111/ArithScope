"""Parallel causal scans for contiguous arithmetic positions, with a compact resumable state."""
from __future__ import annotations

from fractions import Fraction
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from arithscope import arith
from arithscope.bias import DEFAULT_ORDERS, _check_positions
from experiments.integer_basis import compile_basis
from experiments.streaming_evidence import StreamingEvidence


def _regular(pos, n):
    _check_positions(pos, pos)
    if pos.shape != (n,) or (n > 1 and not torch.equal(pos[1:].long(), pos[:-1].long() + 1)):
        raise ValueError("expected shared unit-stride positions")


def _scan(features, orders, weights, carry=None, start=0):
    batch, n, width = features.shape
    result = weights.new_zeros(batch, n, width)
    bins = []
    offset = 0
    for i, d in enumerate(orders):
        left = start % d
        x = F.pad(features, (0, 0, left, (-(n + left)) % d))
        prefix = x.reshape(batch, -1, d, width).cumsum(1)
        if carry is not None:
            prefix = prefix + carry[:, None, offset:offset+d]
        bins.append(prefix[:, -1])
        local = prefix.flatten(1, 2)[:, left:left+n]
        result = result + local.to(weights.dtype) * weights[i]
        offset += d
    return result, torch.cat(bins, dim=1)


class RegularEvidence(StreamingEvidence):
    def __init__(self, head):
        super().__init__(head)
        basis = compile_basis(tuple(head.kernel.orders), mode="mixed")
        self.width = basis.width
        index = [(d, r) for d in self.divisors for r in range(d)]
        expand = torch.zeros(len(index), self.width, dtype=torch.long)
        for j, (d, r) in enumerate(index):
            for k, w in basis.histogram(d, r):
                expand[j, k] = w
        ids = {pair: i for i, pair in enumerate(index)}
        self.register_buffer("select", torch.tensor([ids[p] for p in basis.slots], device=head.w_out.device),
                             persistent=False)
        self.register_buffer("expand_state", expand.to(head.w_out.device), persistent=False)
        self.max_l1 = int(expand.abs().sum(1).max())

    def counts(self, tokens, positions, key_padding_mask=None, *, state=None):
        if tokens.ndim != 2 or tokens.dtype != torch.long or tokens.device != self.moduli.device:
            raise ValueError("expected int64 tokens on head device")
        batch, n = tokens.shape
        _regular(positions, n)
        if positions.device != tokens.device:
            raise ValueError("mismatched positions device")
        if key_padding_mask is not None and (key_padding_mask.shape != tokens.shape or
                key_padding_mask.dtype != torch.bool or key_padding_mask.device != tokens.device):
            raise ValueError("invalid mask")
        vocab = self.head.w_out.size(1)
        beta = self.head.kernel.beta
        shape = (batch, self.width, vocab)
        carry = None
        if state is not None:
            layout, hist = state
            if (layout != self.divisors or hist.dtype != torch.long or hist.shape != shape
                    or hist.device != tokens.device):
                raise ValueError("invalid state")
            if hist.numel() and (int(hist.min()) < 0 or int(hist.max()) > (2**63 - 1 - n) // self.max_l1):
                raise OverflowError("unsafe counter")
            carry = (self.expand_state[None, :, :, None] * hist[:, None]).sum(2)
        if not n or not batch:
            return beta.new_empty(batch, n, vocab), (self.divisors, tokens.new_zeros(shape) if state is None else hist.clone())
        features = F.one_hot(tokens, vocab)
        if key_padding_mask is not None:
            features = features * key_padding_mask.unsqueeze(-1)
        weights = (beta.double() / self.phi) @ self.transform.double()
        out, final = _scan(features, self.divisors, weights, carry, int(positions[0]))
        return out.to(beta.dtype), (self.divisors, final.index_select(1, self.select))


class MomentHead(nn.Module):
    """One structured head with a key-dependent mass and unit-bounded vector values."""

    def __init__(self, receipt, mode):
        super().__init__()
        if mode not in ("target", "surrogate", "minimax"):
            raise ValueError("invalid head mode")
        self.mode = mode
        self.orders = DEFAULT_ORDERS
        coeff = tuple(map(Fraction, receipt["coefficients"]))
        if tuple(receipt["spec"]["orders"]) != self.orders or len(coeff) != len(self.orders):
            raise ValueError("unexpected bank")
        weights = [sum(c * d * arith.mobius(m // d) / arith.euler_phi(m)
                       for c, m in zip(coeff, self.orders) if m % d == 0) for d in self.orders]
        self.register_buffer("weights", torch.tensor(list(map(float, weights)), dtype=torch.double))
        self._row = None
        self.bound = float(receipt["proof"]["rational_primal_relative_upper"])

    def forward(self, k, v):
        batch, n, width = k.shape
        mass = k[..., :1].double().clamp(-8, 8).exp()
        values = v.double() / v.double().norm(dim=-1, keepdim=True).clamp_min(1)
        features = torch.cat((mass, mass * values), dim=-1)
        if self.mode == "minimax":
            sums, _ = _scan(features, self.orders, self.weights)
        else:
            offsets = torch.arange(n, device=k.device)
            if self._row is None or self._row.device != k.device or len(self._row) != n:
                if self.mode == "target":
                    row = torch.zeros(n, dtype=torch.double, device=k.device)
                    for m in self.orders:
                        table = row.new_tensor(list(map(float, arith.kernel_table(m))))
                        row.add_(table[offsets % m])
                    row = (row / len(self.orders) - 1).exp()
                else:
                    row = sum(w * (offsets % d == 0) for w, d in zip(self.weights.unbind(), self.orders))
                self._row = row
            row = self._row
            parts = []
            for start in range(0, n, 1024):
                stop = min(n, start + 1024)
                diff = offsets[start:stop, None] - offsets[None, :stop]
                matrix = row[diff.clamp_min(0)].masked_fill_(diff < 0, 0)
                parts.append(matrix @ features[:, :stop])
            sums = torch.cat(parts, dim=1)
        scale = 1 if self.mode == "target" else 1 - self.bound**2
        return scale * sums[..., 1:] / sums[..., :1]


class HybridAttention(nn.Module):
    """Replace only the final head of a RoPE layer. Retain SDPA for every other head."""

    def __init__(self, base, moment):
        super().__init__()
        if len(base.biases) or base.window is not None or base.num_heads < 2:
            raise ValueError("expected full causal layer without additive biases")
        self.base = base
        self.moment = moment

    def forward(self, x, positions, key_padding_mask=None, backend="sdpa"):
        if key_padding_mask is not None or backend != "sdpa":
            raise ValueError("hybrid benchmark requires unpadded SDPA")
        _regular(positions, x.size(1))
        q, k, v = self.base._qkv(x, positions)
        main = F.scaled_dot_product_attention(q[:, :-1], k[:, :-1], v[:, :-1],
                                              is_causal=True, scale=1 / sqrt(self.base.head_dim))
        last = self.moment(k[:, -1], v[:, -1]).to(main.dtype)
        combined = torch.cat((main, last.unsqueeze(1)), dim=1)
        return self.base.proj(combined.transpose(1, 2).reshape_as(x))
