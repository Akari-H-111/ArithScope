"""Opt-in CPU scans for an arithmetic EvidenceHead. Requires a C11 compiler."""

from __future__ import annotations

import ctypes as ct
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from arithscope import arith
from arithscope.bias import _check_positions
from experiments.integer_basis import Basis, compile_basis
from experiments.streaming_evidence import StreamingEvidence


@lru_cache(maxsize=1)
def _native():
    with TemporaryDirectory() as tmp:
        library = Path(tmp, "scan.so")
        source = Path(__file__).with_name("integer_scan.c")
        subprocess.run(["cc", "-O3", "-std=c11", "-ffp-contract=off", "-fPIC", "-shared",
                        str(source), "-o", str(library)], check=True)
        scan = ct.CDLL(str(library)).scan
    scan.argtypes = [ct.c_int64] * 5 + [ct.c_void_p] * 12
    scan.restype = ct.c_int
    return scan


@dataclass(frozen=True)
class IntegerState:
    layout: tuple[str, tuple[int, ...]]
    counters: torch.Tensor


def _table(basis: Basis, orders):
    slots = {slot: i for i, slot in enumerate(basis.slots)}
    writes, reads, offsets = [], [], [(0, 0)]
    bound = 1
    start = 0
    for m in orders:
        stop = start + arith.euler_phi(m)
        for r in range(m):
            if basis.mode == "mixed":
                if (m, r) in slots:
                    writes.append((slots[m, r], 1))
                coefficients = basis.histogram(m, r)
            else:
                writes.extend((i, v) for i, v in basis.encode(r) if start <= i < stop)
                coefficients = basis.decode(m, r)
            bound = max(bound, sum(abs(w) for _, w in coefficients))
            reads.extend(coefficients)
            offsets.append((len(writes), len(reads)))
        start = stop
    return offsets, writes, reads, bound


class IntegerEvidence(StreamingEvidence):
    """mixed/path operate in place on a private snapshot. expanded uses divisor scratch."""

    def __init__(self, head, *, mode="auto"):
        super().__init__(head)
        if head.w_out.device.type != "cpu" or not head.w_out.size(1):
            raise ValueError("a CPU head with positive vocabulary size is required")
        if mode not in ("auto", "expanded", "mixed", "path", "divisor"):
            raise ValueError("unknown scan mode")
        self.mode = mode
        orders = tuple(sorted(head.kernel.orders))
        self._bound = 1
        self._tables = (None, None, None)
        self._terms = self.divisors
        layout = "divisor"
        if mode != "divisor":
            basis = compile_basis(orders, mode="mixed" if mode == "expanded" else mode)
            layout = basis.mode
            if mode == "auto":
                self.mode = "expanded" if layout == "mixed" else "path"
            self.width = basis.width
            if layout == "path":
                self._terms = orders
                self._perm = torch.tensor([head.kernel.orders.index(m) for m in orders], dtype=torch.long, device="cpu")
            offsets, writes, reads, self._bound = _table(basis, self._terms)
            if self.mode == "expanded":
                self._expand = torch.zeros(sum(orders), self.width, dtype=torch.long, device="cpu")
                for i, ((_, lo), (_, hi)) in enumerate(zip(offsets, offsets[1:])):
                    for j, w in reads[lo:hi]:
                        self._expand[i, j] = w
                self._select = torch.tensor([sum(d for d in orders if d < m) + r for m, r in basis.slots], device="cpu")
            else:
                self._tables = tuple(torch.tensor(a, dtype=torch.long, device="cpu") for a in (offsets, writes, reads))
        self._layout = (layout, orders)
        self._mods = torch.tensor(self._terms, dtype=torch.long, device="cpu")
        _native()

    def _validate(self, tokens, positions, key_padding_mask):
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be int64 [B, N]")
        batch, n = tokens.shape
        vocab = self.head.w_out.size(1)
        if tokens.device != self.moduli.device or positions.device != tokens.device:
            raise ValueError("tokens, positions and head must share a device")
        if tokens.numel() and (int(tokens.min()) < 0 or int(tokens.max()) >= vocab):
            raise ValueError("token outside input vocabulary")
        _check_positions(positions, positions)
        if positions.shape not in ((n,), (batch, n)):
            raise ValueError("positions must be [N] or [B, N]")
        if key_padding_mask is None:
            valid = torch.ones_like(tokens)
        else:
            if (key_padding_mask.shape != tokens.shape or key_padding_mask.dtype != torch.bool
                    or key_padding_mask.device != tokens.device):
                raise ValueError("key_padding_mask must be bool [B, N]")
            valid = key_padding_mask.to(tokens)

        return valid

    def _weights(self):
        return (self.head.kernel.beta.double() / self.phi) @ self.transform.double()

    def _snapshot(self, state, batch, n, vocab):
        shape = (batch, self.width, vocab)
        if state is None:
            return torch.zeros((batch, sum(self._terms), vocab) if self.mode == "expanded" else shape,
                               dtype=torch.long, device="cpu")
        if not isinstance(state, IntegerState) or state.layout != self._layout:
            raise ValueError("incompatible integer basis")
        h = state.counters
        if h.shape != shape or h.device.type != "cpu" or h.dtype != torch.long:
            raise ValueError("incompatible integer state")
        limit = (2**63 - 1) // self._bound - n
        if h.numel() and (int(h.min()) < -limit or int(h.max()) > limit):
            raise OverflowError("unsafe int64 accumulation")
        if self.mode == "expanded":
            return self._expand @ h
        return h.clone(memory_format=torch.contiguous_format)

    def counts(self, tokens, positions, key_padding_mask=None, *, state=None):
        if tokens.device.type != "cpu" or self.head.w_out.device.type != "cpu":
            raise ValueError("integer scan requires CPU tensors")
        valid = self._validate(tokens, positions, key_padding_mask)
        batch, n = tokens.shape
        vocab = self.head.w_out.size(1)
        hist = self._snapshot(state, batch, n, vocab)
        if self.mode == "path":
            weights = (self.head.kernel.beta.double() / self.phi)[self._perm]
        else:
            weights = self._weights()
        if weights.shape != (len(self._terms),) or weights.dtype != torch.float64 or weights.device.type != "cpu":
            raise ValueError("unexpected weight layout")
        out = torch.zeros(batch, n, vocab, dtype=torch.float64, device="cpu")
        channels = out.new_empty(batch, n, len(self._terms), vocab) if weights.requires_grad else None
        scratch = hist.new_empty(vocab)
        # Keep owning references to contiguous CPU tensors for the duration of the native call.
        if batch and n:
            buffers = (tokens.resolve_neg().contiguous(), positions.long().expand_as(tokens).resolve_neg().contiguous(),
                       valid.resolve_neg().contiguous(), hist, self._mods, *self._tables,
                       weights.resolve_neg().contiguous(), out, channels, scratch)
            if any(a is not None and (a.device.type != "cpu" or a.layout != torch.strided or
                                      not a.is_contiguous() or a.is_neg()) for a in buffers):
                raise ValueError("invalid scan buffer")
            if _native()(batch, n, vocab, hist.size(1), len(self._terms),
                         *(a.data_ptr() if a is not None else None for a in buffers)):
                raise ValueError("token outside input vocabulary")
        if channels is not None:
            out = (channels * weights[None, None, :, None]).sum(2)
        if self.mode == "expanded":
            hist = hist.index_select(1, self._select)
        return out.to(self.head.kernel.beta.dtype), IntegerState(self._layout, hist)
