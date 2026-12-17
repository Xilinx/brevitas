# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from copy import deepcopy

from accelerate.hooks import add_hook_to_module
from accelerate.hooks import AlignDevicesHook
from accelerate.hooks import attach_align_device_hook
from accelerate.hooks import remove_hook_from_module
from accelerate.utils import OffloadedWeightsLoader
from accelerate.utils import PrefixedDataset
from accelerate.utils import set_module_tensor_to_device
import pytest
import torch
from torch import nn

from brevitas import config
from brevitas.graph.calibrate import calibration_mode
from brevitas.nn import QuantIdentity
from brevitas.nn import QuantLinear
from brevitas.quant.scaled_int import Int8ActPerTensorFloat
from brevitas.quant.scaled_int import Int8WeightPerTensorFloat
from brevitas.quant.shifted_scaled_int import ShiftedUint8ActPerTensorFloat
from brevitas.utils.torch_utils import materialized_params
from brevitas_examples.common.accelerate_utils.accelerate import align_input
from brevitas_examples.common.accelerate_utils.accelerate import allocate_params
from brevitas_examples.common.accelerate_utils.accelerate import offload_params
from brevitas_examples.common.accelerate_utils.accelerate import remove_hooks

pytestmark = pytest.mark.llm


def quantized_model():
    return nn.Sequential(
        QuantLinear(
            16, 16, weight_quant=Int8WeightPerTensorFloat, input_quant=Int8ActPerTensorFloat))


def assert_quantization_is_intact(model):
    quant_linear = model[0]
    assert model(torch.ones(1, 16)).shape == (1, 16)
    assert quant_linear.quant_weight().bit_width == 8


def test_remove_hook_from_module_on_quantized_model():
    model = quantized_model()

    # accelerate >= 1.16 removes the attributes it added to a module by probing every value in
    # the module __dict__ with getattr(value, "_accelerate_added_attribute", False). A Brevitas
    # quantizer proxy keeps the injector class of its quantizer in the __dict__, so the attribute
    # lookup on that class has to fail with an AttributeError for the getattr default to be used.
    remove_hook_from_module(model, recurse=True)

    assert_quantization_is_intact(model)


def test_remove_hooks_after_align_input():
    model = quantized_model()
    align_input(model, {"": "cpu"})
    assert hasattr(model, "_hf_hook")

    # This is the code path the LLM examples take when more than one device is used, i.e. a
    # quantized model with an accelerate hook attached is passed back to accelerate.
    remove_hooks(model)

    assert not any(hasattr(module, "_hf_hook") for module in model.modules())
    assert_quantization_is_intact(model)


class _Block(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x):
        return self.linear(x)


class _BlockModel(nn.Module):
    _no_split_modules = ["_Block"]

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(2)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_align_input_hooks_the_blocks():
    # With a single device, the blocks are hooked too, so that calling a block directly (e.g., in
    # block-wise GPxQ) moves its inputs to the execution device
    model = _BlockModel()
    align_input(model, {"": "cpu"})
    for block in model.blocks:
        assert str(block._hf_hook.execution_device) == "cpu"
    assert not hasattr(model.blocks[0].linear, "_hf_hook")
    remove_hooks(model)
    assert not any(hasattr(module, "_hf_hook") for module in model.modules())


def test_remove_hooks_restores_tensors_added_or_removed_while_offloaded():
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4))
    model[1].register_buffer('weight_orig', model[1].weight.detach().clone())
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    # Offload both layers to CPU as dispatch_model does: the parameters go to the meta device and
    # their values are kept in the weights map
    weights = OffloadedWeightsLoader(state_dict={k: v.clone() for k, v in reference.items()})
    for i in range(2):
        add_hook_to_module(
            model[i],
            AlignDevicesHook(
                execution_device='cpu',
                offload=True,
                weights_map=PrefixedDataset(weights, f'{i}.'),
                offload_buffers=True))
    assert model[0].weight.is_meta

    # While offloaded, a bias is added (e.g., by bias correction), and its value is written to the
    # weights map before being moved back to the meta device, as offload_params does
    bias = torch.randn(4)
    model[0].register_parameter('bias', nn.Parameter(bias.clone()))
    weights.state_dict['0.bias'] = bias.clone()
    set_module_tensor_to_device(model[0], 'bias', 'meta')
    # ... and weight_orig is removed (e.g., by remove_weight_orig)
    del model[1].weight_orig

    remove_hooks(model)

    assert torch.equal(model[0].bias, bias)
    assert not hasattr(model[1], 'weight_orig')
    for name, tensor in model.state_dict().items():
        if name in reference:
            assert torch.equal(tensor, reference[name])


class _Scale(nn.Module):

    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.ones(4))

    def forward(self, x):
        return x * self.value


class _ScaledLinear(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.scale = _Scale()

    def forward(self, x):
        return self.scale(x @ self.weight.t())


def test_materialized_params_keeps_values_across_forwards_while_offloaded():
    # As offload_model does, each module with parameters gets its own offloading hook, e.g. a layer
    # and the scale of its weight quantizer
    layer = _ScaledLinear()
    weights = OffloadedWeightsLoader(
        state_dict={
            k: v.clone() for k, v in layer.state_dict().items()})
    for module, prefix in ((layer, ''), (layer.scale, 'scale.')):
        add_hook_to_module(
            module,
            AlignDevicesHook(
                execution_device='cpu', offload=True, weights_map=PrefixedDataset(weights, prefix)))
        module.allocate_params = allocate_params
        module.offload_params = offload_params
    assert layer.scale.value.is_meta

    new_value = torch.full((4,), 2.)
    with materialized_params(layer):
        # e.g. PiSO writes the scale, then GPTQ runs the quantizer: the forward must not reload the
        # previous value from the offloaded copy, nor move the scale back to the meta device
        layer.scale.value.data.copy_(new_value)
        layer(torch.ones(1, 4))
        assert torch.equal(layer.scale.value, new_value)
    assert layer.scale.value.is_meta
    assert torch.equal(weights.state_dict['scale.value'], new_value)


@pytest.mark.skipif(
    config.JIT_ENABLED,
    reason="accelerate cannot offload the TorchScript modules of the quantizers")
def test_calibration_of_offloaded_activation_quantizer():
    # The calibrated scale and zero point are written to their value at the end of calibration,
    # outside of any forward: on an offloaded quantizer they must reach the offloaded copy
    torch.manual_seed(0)
    reference = QuantIdentity(ShiftedUint8ActPerTensorFloat)
    offloaded = deepcopy(reference)
    # As offload_model does: full state dict, a hook on each module with parameters
    full_state_dict = config._FULL_STATE_DICT
    config._FULL_STATE_DICT = True
    try:
        weights = OffloadedWeightsLoader(
            state_dict={
                k: v.clone() for k, v in offloaded.state_dict().items()})
    finally:
        config._FULL_STATE_DICT = full_state_dict
    attach_align_device_hook(offloaded, execution_device='cpu', offload=True, weights_map=weights)
    for module in offloaded.modules():
        if hasattr(module, '_hf_hook'):
            module.allocate_params = allocate_params
            module.offload_params = offload_params

    data = [torch.randn(4, 8) for _ in range(3)]
    for model in (reference, offloaded):
        with torch.no_grad(), calibration_mode(model):
            for x in data:
                model(x)
    x = torch.randn(4, 8)
    with torch.no_grad():
        assert torch.equal(offloaded(x), reference(x))
