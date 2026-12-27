import pytest
import torch

from kvern.experiments.quantization import quantize_rows


@pytest.mark.parametrize("bits", [4, 8])
def test_per_row_error_and_storage(bits):
    weights = torch.tensor([[-1.0, 0.2, 0.99, 0.0], [0.0] * 4, [32.0, -1.0, 0.0, 0.7]])
    packed = quantize_rows(weights, bits)
    assert packed.nbytes == weights.numel() * bits // 8 + weights.size(0) * 4
    restored = packed.dequantize()
    assert torch.isfinite(restored).all()
    assert torch.equal(restored[1], weights[1])
    assert ((restored - weights).abs() <= 0.5 * packed.scales + 1e-6).all()


def test_int4_packs_two_codes_in_one_byte():
    packed = quantize_rows(torch.tensor([[-7.0, 7.0, 0.0, -1.0]]), 4)
    assert packed.codes.tolist() == [[0x1F, 0x87]]
    with pytest.raises(ValueError, match="even"):
        quantize_rows(torch.ones(2, 3), 4)
