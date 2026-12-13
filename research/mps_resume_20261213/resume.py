from __future__ import annotations

import torch

from arithscope.bias import _check_positions
from experiments.streaming_evidence import EvidenceState
from research.mps_evidence_20261213.bench_mps import MPSStreamingEvidence


class Resumable(MPSStreamingEvidence):
    def counts(self, tokens, positions, key_padding_mask=None, *, state=None):
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be int64 [B, N]")
        batch, length = tokens.shape
        if tokens.device.type != "mps" or tokens.device != self.moduli.device or positions.device != tokens.device:
            raise ValueError("incompatible device")
        _check_positions(positions, positions)
        if positions.shape not in ((length,), (batch, length)):
            raise ValueError("incompatible positions")
        if key_padding_mask is None:
            key_padding_mask = torch.ones_like(tokens, dtype=torch.bool)
        if (
            key_padding_mask.shape != tokens.shape
            or key_padding_mask.device != tokens.device
            or key_padding_mask.dtype != torch.bool
        ):
            raise ValueError("incompatible mask")
        vocab = self.head.w_out.size(1)
        shape = batch, self.width, vocab
        if state is not None:
            h = state.histogram
            if (
                state.divisors != self.divisors
                or h.shape != shape
                or h.device != tokens.device
                or h.dtype != torch.long
            ):
                raise ValueError("incompatible state")
        if length:
            return super().counts(tokens, positions, key_padding_mask, state=state)
        hist = tokens.new_zeros(shape) if state is None else state.histogram.clone()
        return self.head.w_out.new_empty(batch, 0, vocab), EvidenceState(self.divisors, hist)
