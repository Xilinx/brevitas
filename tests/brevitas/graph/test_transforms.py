# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator

from packaging import version
import pytest
import pytest_cases
import torch
from torch import nn
from torchvision import models

from brevitas.fx import symbolic_trace
from brevitas.graph import AvgPoolToQuantDepthwiseConv
from brevitas.graph import DuplicateSharedStatelessModule
from brevitas.graph import FnToModule
from brevitas.graph import MeanMethodToAdaptiveAvgPool2d
from brevitas.graph import MergeBatchNorm
from brevitas.graph import MethodToModule
from brevitas.graph.base import GraphTransform
from brevitas.graph.base import ModuleInstanceRegisterParametrization
from brevitas.graph.base import ModuleInstanceTransformTensor
from brevitas.graph.base import ModuleInstanceWrapModule
from brevitas.graph.base import ModuleToModuleByInstance
from brevitas.nn import QuantConv1d
from brevitas.nn import QuantConv2d
from brevitas.nn import QuantConv3d
from brevitas.nn.equalized_layer import RotatedModule
from brevitas.utils.parametrization_utils import RotationWeightParametrization

SEED = 123456
INPUT_SIZE = (1, 3, 224, 224)
ATOL = 1e-3

from brevitas import config

config.IGNORE_MISSING_KEYS = True

MODELS = ['mobilenet_v2', 'resnet18', 'mnasnet0_5']


@pytest.mark.parametrize("pretrained", [True, False])
@pytest.mark.parametrize("model_name", MODELS)
def test_rewriter_merge_bn(model_name: str, pretrained: bool):
    model = getattr(models, model_name)(pretrained=pretrained)
    model = model.train(False)
    torch.manual_seed(SEED)
    inp = torch.randn(INPUT_SIZE)
    with torch.no_grad():
        graph_model = symbolic_trace(model)
        graph_model.load_state_dict(model.state_dict())
        graph_model.train(False)
        torch.manual_seed(SEED)
        out_gen_model = graph_model(inp)
        graph_model = MergeBatchNorm().apply(graph_model)
        torch.manual_seed(SEED)
        out_gen_model_bn_fused = graph_model(inp)
        is_close = out_gen_model_bn_fused.isclose(out_gen_model, atol=ATOL).all().item()
        for m in graph_model.modules():
            assert not isinstance(m, nn.BatchNorm2d)
        assert is_close


class SharedConvSeparateBN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.bn2 = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn1(self.conv(x)) + self.bn2(self.conv(2 * x + 1))


class SharedConvBN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn(self.conv(x)) + self.bn(self.conv(2 * x + 1))


class SharedConvOneBN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn(self.conv(x)) + self.conv(2 * x + 1)


class SharedBN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn(self.conv1(x)) + self.bn(self.conv2(x))


@pytest.mark.parametrize(
    "model_class, bn_left", [(SharedConvSeparateBN, 2), (SharedConvBN, 0), (SharedConvOneBN, 1),
                             (SharedBN, 1)])
def test_merge_bn_shared_modules(model_class, bn_left):
    torch.manual_seed(SEED)
    model = model_class().double()
    with torch.no_grad():
        for _ in range(10):
            model(torch.randn(8, 3, 8, 8).double())
        model.eval()
        inp = torch.randn(4, 3, 8, 8).double()
        expected = model(inp)
        graph_model = MergeBatchNorm().apply(symbolic_trace(model))
        assert torch.allclose(graph_model(inp), expected)
    assert sum(isinstance(m, nn.BatchNorm2d) for m in graph_model.modules()) == bn_left


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_conv_merge_bn(dims):

    class TestModel(nn.Module):

        def __init__(self, dims):
            super(TestModel, self).__init__()
            layers = []

            if dims == 1:
                layers.append(nn.Conv1d(16, 33, 3, stride=2))
                layers.append(nn.BatchNorm1d(33))
            elif dims == 2:
                layers.append(nn.Conv2d(16, 33, 3, stride=2))
                layers.append(nn.BatchNorm2d(33))
            else:
                layers.append(nn.Conv3d(16, 33, 3, stride=2))
                layers.append(nn.BatchNorm3d(33))

            layers.append(nn.ReLU())

            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    model = TestModel(dims)
    graph = symbolic_trace(model)
    graph = MergeBatchNorm().apply(graph)

    for m in graph.modules():
        if dims == 1:
            assert not isinstance(m, nn.BatchNorm1d)
        elif dims == 2:
            assert not isinstance(m, nn.BatchNorm2d)
        else:
            assert not isinstance(m, nn.BatchNorm3d)


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_avg_pool_to_quant_conv(dims):

    class TestModel(nn.Module):

        def __init__(self, dims):
            super(TestModel, self).__init__()

            if dims == 1:
                self.net = nn.Sequential(nn.AvgPool1d(3, stride=2), nn.ReLU())
            elif dims == 2:
                self.net = nn.Sequential(nn.AvgPool2d(3, stride=2), nn.ReLU())
            else:
                self.net = nn.Sequential(nn.AvgPool3d(3, stride=2), nn.ReLU())

        def forward(self, x):
            return self.net(x)

    model = TestModel(dims)

    args = None
    if dims == 1:
        args = torch.randn(20, 16, 10)
    elif dims == 2:
        args = torch.randn(20, 16, 10, 50)
    else:
        args = torch.randn(20, 16, 10, 50, 100)

    graph = symbolic_trace(model)
    graph = AvgPoolToQuantDepthwiseConv().apply(graph, args)

    has_quant_conv = False
    for m in graph.modules():
        if isinstance(m, (QuantConv1d, QuantConv2d, QuantConv3d)):
            has_quant_conv = True

        assert not isinstance(m, (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d))

    assert has_quant_conv


def test_rewriter_duplicate_shared_relu():

    class TestModel(nn.Module):

        def __init__(self):
            super(TestModel, self).__init__()
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.act(x))

    model = TestModel()
    graph_model = symbolic_trace(model)
    deduplicate_graph_model = DuplicateSharedStatelessModule().apply(graph_model)
    assert hasattr(deduplicate_graph_model, 'act_1')
    assert deduplicate_graph_model.act is not deduplicate_graph_model.act_1


def test_rewriter_duplicate_nested_shared_relu():

    class TestSubModel(nn.Module):

        def __init__(self):
            super(TestSubModel, self).__init__()
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.act(x))

    class TestModel(nn.Module):

        def __init__(self):
            super(TestModel, self).__init__()
            self.sub_model = TestSubModel()

        def forward(self, x):
            return self.sub_model(x)

    model = TestModel()
    graph_model = symbolic_trace(model)
    deduplicate_graph_model = DuplicateSharedStatelessModule().apply(graph_model)
    assert hasattr(deduplicate_graph_model.sub_model, 'act_1')
    assert deduplicate_graph_model.sub_model.act is not deduplicate_graph_model.sub_model.act_1


def test_rewriter_add_fn_to_module():

    class TestModel(nn.Module):

        def forward(self, x):
            return torch.add(x, x)

    model = TestModel()
    graph_model = symbolic_trace(model)
    graph_model = FnToModule(torch.add, TestModel).apply(graph_model)
    # Due to changes in fx after 1.8
    attr_check = getattr(graph_model, 'add_1', None) or getattr(graph_model, 'add', None)
    assert isinstance(attr_check, TestModel)


def test_rewriter_max_pool_to_module():

    class TestModel(nn.Module):

        def forward(self, x):
            return torch.max_pool2d(x, 2, stride=2, padding=1, dilation=1)

    model = TestModel()
    graph_model = symbolic_trace(model)
    graph_model = FnToModule(torch.max_pool2d, nn.MaxPool2d).apply(graph_model)
    inp = torch.randn(2, 10, 10)
    # Due to changes in fx after 1.8
    attr_check = getattr(graph_model, 'max_pool2d_1', None) or getattr(
        graph_model, 'max_pool2d', None)
    assert isinstance(attr_check, nn.MaxPool2d)
    assert (model(inp) == graph_model(inp)).all().item()


def test_rewriter_add_method_to_module():

    class AddModule(nn.Module):

        def forward(self, x, y):
            return torch.add(x, y)

    class TestModel(nn.Module):

        def forward(self, x):
            return x.add(x)

    model = TestModel()
    graph_model = symbolic_trace(model)
    graph_model = MethodToModule('add', AddModule).apply(graph_model)
    inp = torch.randn(2, 10, 10)
    # Due to changes in fx after 1.8
    attr_check = getattr(graph_model, 'add_1', None) or getattr(graph_model, 'add', None)
    assert isinstance(attr_check, AddModule)
    assert (model(inp) == graph_model(inp)).all().item()


def test_rewriter_add_magic_to_module():

    class AddModule(nn.Module):

        def forward(self, x, y):
            return torch.add(x, y)

    class TestModel(nn.Module):

        def forward(self, x):
            return x + x

    model = TestModel()
    graph_model = symbolic_trace(model)
    graph_model = FnToModule(operator.add, AddModule).apply(graph_model)
    inp = torch.randn(2, 10, 10)
    # Due to changes in fx after 1.8
    attr_check = getattr(graph_model, 'add_1', None) or getattr(graph_model, 'add', None)
    assert isinstance(attr_check, AddModule)
    assert (model(inp) == graph_model(inp)).all().item()


def test_rewriter_mean_to_module():

    class TestModel(nn.Module):

        def forward(self, x):
            return x.mean((2, 3))

    model = TestModel()
    graph_model = symbolic_trace(model)
    graph_model = MeanMethodToAdaptiveAvgPool2d().apply(graph_model)
    inp = torch.randn(2, 3, 10, 10)
    # Due to changes in fx after 1.8
    attr_check = getattr(graph_model, 'mean_1', None) or getattr(graph_model, 'mean', None)
    assert isinstance(attr_check, nn.AdaptiveAvgPool2d)
    assert (model(inp) == graph_model(inp)).all().item()


def test_lambda_kwargs():

    class TestModel(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 16, kernel_size=3)

        def forward(self, x):
            return self.conv(x)

    model = TestModel()
    assert model.conv.stride == (1, 1)

    kwargs = {'stride': lambda module, name: 2 if module.in_channels == 3 else 1}
    model = ModuleToModuleByInstance(model.conv, nn.Conv2d, **kwargs).apply(model)
    assert model.conv.stride == (2, 2)


def test_module_instance_register_parametrization():

    class TestModel(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2, bias=False)

        def forward(self, x):
            return self.linear(x)

    class ZeroParametrization(nn.Module):

        def forward(self, x):
            return torch.zeros_like(x)

    model = TestModel()
    model = ModuleInstanceRegisterParametrization(model.linear, "weight",
                                                  ZeroParametrization()).apply(model)
    assert torch.all(model.linear.weight == 0.)


def test_module_instance_wrap_module():

    class TestModel(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2, bias=False)

        def forward(self, x):
            return self.linear(x)

    model = TestModel()
    model = ModuleInstanceWrapModule(
        model.linear, RotatedModule, "layer", {
            "had_mat": None, "k": None}).apply(model)
    assert isinstance(model.linear, RotatedModule)


@pytest_cases.parametrize("axis", [0, 1], ids=lambda axis: f"axis={axis}")
def test_fuse_rotation_weights(axis):

    def rot_func(weight, ort, K):
        return torch.matmul(weight, ort)

    class TestModel(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2, bias=False)

        def forward(self, x):
            return self.linear(x)

    rot_mat = torch.rand(2, 2)
    model_fused = TestModel()
    model_unfused = TestModel()
    model_unfused.linear.weight.data = model_fused.linear.weight.data

    model_fused = ModuleInstanceTransformTensor(
        model_fused.linear, "weight", RotationWeightParametrization(rot_mat, rot_func, axis,
                                                                    None)).apply(model_fused)
    model_unfused = ModuleInstanceRegisterParametrization(
        model_unfused.linear,
        "weight",
        RotationWeightParametrization(rot_mat, rot_func, axis, None)).apply(model_unfused)
    assert torch.all(model_fused.linear.weight == model_unfused.linear.weight)


class _DummyGraphTransform(GraphTransform):

    def apply(self, graph_model):
        return graph_model


@pytest.mark.parametrize("module_batch_dim", [0, 1, 2])
def test_process_input_reads_module_batch_dim(module_batch_dim):
    # _process_input must derive batch_dim from a module.batch_dim attribute when present,
    # independently of named tensors (which are unavailable on PyTorch >= 2.13).
    module = nn.Linear(4, 4)
    module.batch_dim = module_batch_dim
    inp = torch.randn(3, 5, 4)  # plain tensor, no dimension names
    transform = _DummyGraphTransform()
    out_inp, batch_dim = transform._process_input(
        module, args=(inp,), kwargs={'input': inp}, batch_dim=0, use_inp=True)
    assert out_inp is inp
    assert batch_dim == module_batch_dim


def test_process_input_defaults_without_batch_dim():
    # Without a module.batch_dim attribute and without named tensors, the provided default is kept.
    module = nn.Linear(4, 4)
    assert not hasattr(module, 'batch_dim')
    inp = torch.randn(3, 5, 4)
    transform = _DummyGraphTransform()
    _, batch_dim = transform._process_input(
        module, args=(inp,), kwargs={'input': inp}, batch_dim=0, use_inp=True)
    assert batch_dim == 0
