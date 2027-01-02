"""Weight-only storage for an experimental copy of the CPU Qwen decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from kvern.experiments.quantization import QuantizedRows, quantize_rows
from kvern.models.qwen import QwenModel


class PackedLinear(nn.Module):
    """Store a projection in 4 or 8 bits. Rebuild just this matrix for each FP32 multiply."""

    def __init__(self, source: nn.Linear, bits: int):
        super().__init__()
        packed = quantize_rows(source.weight.detach(), bits)
        self.bits = packed.bits
        self.register_buffer("codes", packed.codes)
        self.register_buffer("scales", packed.scales)
        self.register_parameter("bias", source.bias)
        self.train(source.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed = QuantizedRows(self.codes, self.scales, self.bits)
        return F.linear(x, packed.dequantize(), self.bias)


def pack_decoder(model: QwenModel, bits: int) -> None:
    """Replace decoder projections in place. Pass a freshly loaded, unused model."""
    if model.device.type != "cpu" or model.dtype != torch.float32 or model.training:
        raise ValueError("expected an FP32 CPU model in evaluation mode")
    if bits not in (4, 8):
        raise ValueError("choose 4 or 8 bits")
    layers = model.model.layers
    # Keep only the names, so each old FP32 matrix can go away as soon as it is replaced.
    names = [name for name, module in layers.named_modules() if isinstance(module, nn.Linear)]
    if len(names) != 7 * len(layers) or not names:
        raise ValueError("expected seven unpacked projections in each Qwen decoder layer")
    if bits == 4 and any(layers.get_submodule(name).in_features % 2 for name in names):
        raise ValueError("packing requires an even number of columns")
    for name in names:
        layers.set_submodule(name, PackedLinear(layers.get_submodule(name), bits))


def model_storage(model: nn.Module) -> dict[str, int]:
    """Count distinct backing storage, including nonpersistent buffers such as rotary tables."""
    seen = set()

    def count(tensor):
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr())
        if key in seen:
            return 0
        seen.add(key)
        return storage.nbytes()

    packed = [module for module in model.modules() if isinstance(module, PackedLinear)]
    sizes = {
        "parameter_bytes": sum(count(p) for p in model.parameters()),
        "code_bytes": sum(count(m.codes) for m in packed),
        "scale_bytes": sum(count(m.scales) for m in packed),
        "other_buffer_bytes": sum(count(b) for b in model.buffers()),
    }
    return {**sizes, "model_bytes": sum(sizes.values()), "packed_projections": len(packed)}
