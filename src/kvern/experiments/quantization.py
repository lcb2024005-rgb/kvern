"""Symmetric per-output-channel weight quantization with actual nibble packing."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class QuantizedRows:
    codes: Tensor
    scales: Tensor
    bits: int

    @property
    def nbytes(self) -> int:
        return self.codes.nbytes + self.scales.nbytes

    def dequantize(self) -> Tensor:
        if self.bits == 8:
            return self.codes * self.scales
        # One byte holds two unsigned codes. Undo the +8 offset after unpacking.
        pairs = torch.stack((self.codes >> 4, self.codes & 15), dim=-1)
        return (pairs.flatten(1).float() - 8) * self.scales


def quantize_rows(weight: Tensor, bits: int) -> QuantizedRows:
    """Map each row to [-127, 127] or [-7, 7]. Keep one FP32 scale per row."""
    if bits not in (4, 8) or weight.ndim != 2:
        raise ValueError("expected a weight matrix and bits=4 or bits=8")
    if bits == 4 and weight.size(1) % 2:
        raise ValueError("packing requires an even number of columns")

    weight = weight.float()
    limit = (1 << (bits - 1)) - 1
    scales = weight.abs().amax(dim=1, keepdim=True) / limit
    scales = torch.where(scales == 0, 1.0, scales)
    codes = (weight / scales).round().clamp(-limit, limit).to(torch.int8)
    if bits == 4:
        unsigned = (codes + 8).to(torch.uint8)
        codes = (unsigned[:, ::2] << 4) | unsigned[:, 1::2]
    return QuantizedRows(codes, scales, bits)
