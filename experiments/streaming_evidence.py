from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import nn

from arithscope import arith
from arithscope.bias import _check_positions
from arithscope.evidence import EvidenceConfig, EvidenceHead


@dataclass(frozen=True)
class EvidenceState:
    divisors: tuple[int, ...]
    histogram: torch.Tensor  # [batch, sum(divisors), vocab_in], int64


class StreamingEvidence(nn.Module):
    """Wrap an arithmetic EvidenceHead. Each call returns (chunk output, new state)."""

    def __init__(self, head: EvidenceHead):
        super().__init__()
        if head.cfg.kernel != "arith":
            raise ValueError("expected an arith evidence head")
        self.head = head
        orders = head.kernel.orders
        # c_m(n) = sum_{d | m} d mu(m/d) [d | n]. Share each residue histogram across orders.
        rows = [{d: d * arith.mobius(m // d) for d in arith.divisors(m)} for m in orders]
        self.divisors = tuple(sorted({d for row in rows for d, weight in row.items() if weight}))
        self.width = sum(self.divisors)
        buffers = {
            "moduli": self.divisors,
            "starts": list(accumulate(self.divisors, initial=0))[:-1],
            "transform": [[row.get(d, 0) for d in self.divisors] for row in rows],
            "phi": [arith.euler_phi(m) for m in orders],
        }
        for name, data in buffers.items():
            self.register_buffer(name, torch.tensor(data, device=head.w_out.device, dtype=torch.long), persistent=False)

    def counts(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        *,
        state: EvidenceState | None = None,
    ) -> tuple[torch.Tensor, EvidenceState]:
        """Return E [B, N, V_in] for this chunk. True marks a valid key."""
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
            if key_padding_mask.shape != tokens.shape or key_padding_mask.dtype != torch.bool:
                raise ValueError("key_padding_mask must be bool [B, N]")
            valid = key_padding_mask.to(tokens)

        shape = (batch, self.width, vocab)
        if state is None:
            hist = tokens.new_zeros(shape)
        else:
            h = state.histogram
            if state.divisors != self.divisors or h.shape != shape or h.device != tokens.device or h.dtype != torch.long:
                raise ValueError("incompatible evidence state")
            hist = h.clone(memory_format=torch.contiguous_format)

        # Project beta once per chunk. Integer bins stay independent of the current parameters.
        beta = self.head.kernel.beta
        weights = (beta.double() / self.phi) @ self.transform.double()
        flat = hist.flatten(1)
        pos = positions.long().expand(batch, n)
        rows = []
        for i in range(n):
            bins = self.starts + pos[:, i, None] % self.moduli
            indices = bins * vocab + tokens[:, i, None]
            flat.scatter_add_(1, indices, valid[:, i, None].expand_as(indices))
            hits = hist.gather(1, bins.unsqueeze(-1).expand(-1, -1, vocab))
            rows.append((weights @ hits.double()).to(beta.dtype))
        counts = torch.stack(rows, dim=1) if rows else beta.new_empty(batch, 0, vocab)
        return counts, EvidenceState(self.divisors, hist)

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        *,
        state: EvidenceState | None = None,
    ) -> tuple[torch.Tensor, EvidenceState]:
        counts, updated = self.counts(tokens, positions, key_padding_mask, state=state)
        return counts @ self.head.w_out.t(), updated


@torch.no_grad()
def state_sizes():
    stream = StreamingEvidence(EvidenceHead(EvidenceConfig(), 16, 16))
    state = None
    start = 0
    for stop in (1, 128, 1024, 8192):
        pos = torch.arange(start, stop).reshape(1, -1)
        tokens, valid = pos % 16, pos % 5 != 0
        _, state = stream.counts(tokens, pos, valid, state=state)
        prefix_bytes = stop * sum(t.element_size() for t in (tokens, pos, valid))
        yield stop, state.histogram.untyped_storage().nbytes(), prefix_bytes
        start = stop


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("prefix_tokens,histogram_bytes,token_position_mask_bytes")
    for row in state_sizes():
        print(*row, sep=",")
