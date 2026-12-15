# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math

import pytest
import torch
import torch.nn.functional as F

from brevitas.nn import QuantConvTranspose2d
from brevitas.quant import Int8WeightPerTensorFloat
from brevitas.quant import Uint8ActPerTensorFloat
from brevitas.quant_tensor.int_torch_handler import max_acc_bit_width_convtransposeNd

BIT_WIDTH = 4

CONVTRANSPOSE_FN = {1: F.conv_transpose1d, 2: F.conv_transpose2d, 3: F.conv_transpose3d}

# (in_channels, out_channels, kernel_size, stride, dilation, groups)
CONVTRANSPOSE_CONFIGS = [
    (4, 8, (3,), (1,), (1,), 1),
    (8, 4, (3, 3), (1, 1), (1, 1), 1),  # more input than output channels
    (2, 16, (5, 5), (2, 2), (1, 1), 1),  # more output than input channels
    (8, 4, (3, 3), (2, 2), (1, 1), 2),
    (4, 8, (4, 4), (2, 2), (1, 1), 4),
    (4, 8, (3, 5), (1, 2), (1, 1), 1),  # non-square kernel and stride
    (4, 4, (3, 3), (2, 2), (2, 2), 1),  # dilation that shares a factor with the stride
    (4, 4, (4, 4), (4, 2), (2, 3), 2),
    (4, 8, (3, 3, 3), (1, 1, 1), (1, 1, 1), 1),
    (4, 4, (2, 3, 4), (2, 1, 2), (1, 1, 2), 2),
    (4, 8, (2, 3), (4, 5), (1, 1), 1),  # stride larger than the kernel
]


def reference_max_acc_bit_width(in_channels, out_channels, kernel_size, stride, dilation, groups):
    """Bit width of the largest accumulator, measured on an input and a weight that are all
    max_int(BIT_WIDTH, signed=False), which is the worst case assumed by the handler."""
    max_val = 2 ** BIT_WIDTH - 1
    # Large enough for some output element to see every kernel tap that can reach it
    spatial = tuple((k - 1) * d + 2 * s + 1 for k, s, d in zip(kernel_size, stride, dilation))
    inp = torch.full((1, in_channels) + spatial, float(max_val), dtype=torch.float64)
    weight = torch.full((in_channels, out_channels // groups) + kernel_size,
                        float(max_val),
                        dtype=torch.float64)
    out = CONVTRANSPOSE_FN[len(kernel_size)](
        inp, weight, stride=stride, dilation=dilation, groups=groups)
    return math.ceil(math.log2(out.max().item()))


@pytest.mark.parametrize(
    'in_channels, out_channels, kernel_size, stride, dilation, groups', CONVTRANSPOSE_CONFIGS)
def test_max_acc_bit_width_convtranspose(
        in_channels, out_channels, kernel_size, stride, dilation, groups):
    weight_shape = (in_channels, out_channels // groups) + kernel_size
    bit_width = max_acc_bit_width_convtransposeNd(
        torch.tensor(float(BIT_WIDTH)),
        torch.tensor(float(BIT_WIDTH)),
        weight_shape,
        stride=stride,
        dilation=dilation,
        groups=groups)
    expected = reference_max_acc_bit_width(
        in_channels, out_channels, kernel_size, stride, dilation, groups)
    assert bit_width.item() == expected


# F.conv_transpose2d takes ints or tuples, by position or by name, and has defaults.
# Each case is (weight_shape, args, kwargs, reference config as in CONVTRANSPOSE_CONFIGS).
CONVTRANSPOSE_CALLS = {
    'int_kwargs': (
        (4, 8, 3, 3), (), dict(stride=2, dilation=2, groups=2), (4, 16, (3, 3), (2, 2), (2, 2), 2)),
    'positional': (
        (4, 8, 3, 3), ((2, 2), 0, 0, 2, (2, 2)), dict(), (4, 16, (3, 3), (2, 2), (2, 2), 2)),
    'single_element_tuples': (
        (4, 8, 3, 3), (), dict(stride=(2,), dilation=(2,)), (4, 8, (3, 3), (2, 2), (2, 2), 1)),
    'single_element_tuples_3d': ((4, 8, 3, 3, 3), (),
                                 dict(stride=[2], dilation=(2,),
                                      groups=2), (4, 16, (3, 3, 3), (2, 2, 2), (2, 2, 2), 2)),
    'defaults': ((4, 8, 3, 3), (), dict(), (4, 8, (3, 3), (1, 1), (1, 1), 1)),}


@pytest.mark.parametrize('call', CONVTRANSPOSE_CALLS.values(), ids=CONVTRANSPOSE_CALLS.keys())
def test_max_acc_bit_width_convtranspose_call_styles(call):
    weight_shape, args, kwargs, config = call
    bit_width = torch.tensor(float(BIT_WIDTH))
    result = max_acc_bit_width_convtransposeNd(bit_width, bit_width, weight_shape, *args, **kwargs)
    assert result.item() == reference_max_acc_bit_width(*config)


class Int4Weight(Int8WeightPerTensorFloat):
    bit_width = BIT_WIDTH


class Uint4Act(Uint8ActPerTensorFloat):
    bit_width = BIT_WIDTH


@pytest.mark.parametrize(
    'in_channels, out_channels, kernel_size, stride, dilation, groups',
    [config for config in CONVTRANSPOSE_CONFIGS if len(config[2]) == 2])
def test_quant_convtranspose2d_output_bit_width(
        in_channels, out_channels, kernel_size, stride, dilation, groups):
    layer = QuantConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        dilation=dilation,
        groups=groups,
        input_quant=Uint4Act,
        weight_quant=Int4Weight,
        return_quant_tensor=True)
    out = layer(torch.rand(1, in_channels, 8, 8))
    expected = reference_max_acc_bit_width(
        in_channels, out_channels, kernel_size, stride, dilation, groups)
    assert out.bit_width.item() == expected
