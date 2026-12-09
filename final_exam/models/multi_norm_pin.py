"""Native pin baselines with tokenwise LayerNorm in their BatchNorm positions.

Constructing the original architecture first preserves its initialization order.
Only MaskedBatchNorm modules are replaced; attention, pooling, residual paths,
existing LayerNorm modules and readout structure are inherited unchanged.
"""
import torch
from torch import nn

from .accformer_pin import ACCFormerEncoderPin, ACCFormerDecoderPin
from .common import MaskedBatchNorm
from .graph_pin import DeepGENEncoderPin, DeepGENReadoutPin


class MaskedLayerNormPin(nn.LayerNorm):
    """Normalize each token's feature axis, preserving zero masked rows."""

    def forward(self, values, valid=None):
        if valid is None:
            return super().forward(values)
        output = torch.zeros_like(values)
        output[valid] = super().forward(values[valid])
        return output


def _replace_batchnorm_pin(module):
    for name, child in module.named_children():
        if isinstance(child, MaskedBatchNorm):
            replacement = MaskedLayerNormPin(child.num_features, eps=child.eps,
                                             elementwise_affine=child.affine)
            if child.affine:
                replacement = replacement.to(device=child.weight.device, dtype=child.weight.dtype)
                with torch.no_grad():
                    replacement.weight.copy_(child.weight)
                    replacement.bias.copy_(child.bias)
            replacement.train(child.training)
            setattr(module, name, replacement)
        else:
            _replace_batchnorm_pin(child)


class MultiACCFormerEncoderPin(ACCFormerEncoderPin):
    def __init__(self, config, prep):
        super().__init__(config, prep)
        _replace_batchnorm_pin(self)


class MultiACCFormerDecoderPin(ACCFormerDecoderPin):
    def __init__(self, config, num_metrics):
        super().__init__(config, num_metrics)
        _replace_batchnorm_pin(self)


class MultiDeepGENEncoderPin(DeepGENEncoderPin):
    def __init__(self, config, prep):
        super().__init__(config, prep)
        _replace_batchnorm_pin(self)


class MultiDeepGENReadoutPin(DeepGENReadoutPin):
    def __init__(self, config, num_metrics):
        super().__init__(config, num_metrics)
        _replace_batchnorm_pin(self)
