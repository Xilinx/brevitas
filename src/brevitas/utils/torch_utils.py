# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
from functools import wraps
from typing import Optional
from typing import Tuple

import torch
import torch.distributed as dist
from torch.nn import Sequential

import brevitas
from brevitas.function.ops_ste import floor_ste

# Named tensors (Tensor.rename/rename_/names) were removed in PyTorch 2.13
NAMED_TENSORS_SUPPORTED = hasattr(torch.Tensor, 'rename')


def rename_tensor(tensor: torch.Tensor, *names: Optional[str]) -> torch.Tensor:
    # Out-of-place rename, no-op when named tensors are unsupported (PyTorch >= 2.13)
    if NAMED_TENSORS_SUPPORTED:
        return tensor.rename(*names)
    return tensor


def rename_tensor_(tensor: torch.Tensor, *names: Optional[str]) -> torch.Tensor:
    # In-place rename, no-op when named tensors are unsupported (PyTorch >= 2.13)
    if NAMED_TENSORS_SUPPORTED:
        tensor.rename_(*names)
    return tensor


class StopFwdException(Exception):
    """Used to throw and catch an exception to stop traversing the graph."""
    pass


class TupleSequential(Sequential):

    def output(self, mod, input):
        if isinstance(input, tuple):
            return mod(*input)
        else:
            return mod(input)

    def forward(self, *input):
        modules = list(self._modules.values())
        out = self.output(modules[0], input)
        for mod in modules[1:]:
            out = self.output(mod, out)
        return out


class KwargsForwardHook(torch.nn.Module):

    def __init__(self, module, hook_fn):
        super().__init__()
        self.module = module
        self.hook_fn = hook_fn

    def forward(self, *args, **kwargs):
        out = self.module(*args, **kwargs)
        args = args + (out,)
        self.hook_fn(self.module, *args, **kwargs)
        return out


def torch_partial_deepcopy(model):
    """
    Performs a deepcopy of a torch.nn.Module, except for all the parameters that are instead passed by reference
    """
    memo = {}
    for p in model.parameters():
        memo[id(p)] = copy.copy(p)  # Shallow copy of parameters
    model_copy = copy.deepcopy(model, memo)
    return model_copy


def kthvalue(
    x: torch.Tensor,
    k: int,
    dim: Optional[int] = None,
    keepdim: bool = False,
    out: Optional[Tuple[torch.Tensor, torch.LongTensor]] = None
) -> Tuple[torch.Tensor, torch.LongTensor]:
    # As of torch 2.1, there is no kthvalue implementation:
    # - In CPU for float16
    # - In GPU for bfloat16
    # In these cases we cast to float32 and then go back to the original dtype
    dtype = x.dtype
    device = str(x.device)

    # We do not support out as buffer for the output, since we cannot control its dtype
    if out is not None:
        raise RuntimeError("out argument for kthvalue not supported")

    if (dtype == torch.float16 and 'cpu' in device) or \
        (dtype == torch.bfloat16 and 'cuda' in device):
        x = x.type(torch.float32)

    # PyTorch specify None as default for `dim` but it breaks if we specifically pass None
    if dim is not None:
        x, indices = torch.kthvalue(x, k, dim=dim, keepdim=keepdim)
    else:
        x, indices = torch.kthvalue(x, k, keepdim=keepdim)

    if x.dtype != dtype:
        x = x.type(dtype)
    return (x, indices)


def same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return ``True`` if two tensors share the same underlying storage.

    This is robust to views (e.g. ``weight[slice(None)]``), which share storage with the
    source tensor while being distinct Python objects, and to distinct ``Parameter`` objects
    that share the same storage across different versions of a model (e.g. eager vs FX).
    """
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


class materialized_params:
    """Materialize the parameters of modules offloaded with accelerate for the duration of the block.

    Modules offloaded by `offload_model` (brevitas_examples) hold their parameters on the meta device
    and expose `allocate_params` / `offload_params`. On enter, the parameters are loaded on the
    execution device. On exit, also on early returns and exceptions, `offload_params` writes their
    current values back to the offloaded copy (`update_internal_dict`) and releases them.

    Within the block, the accelerate hooks of the loaded modules and of their submodules (e.g., the
    weight quantizer of a layer) are suspended. Otherwise each forward in the block would reload the
    parameters from the offloaded copy, discarding the values written since they were loaded, and
    move them back to the meta device: writing back after each forward (as `update_internal_dict`
    does in the LLM entry point) cannot prevent the reload, which happens first.

    Modules are left in the state they had on enter: modules that are not offloaded, or whose
    parameters are already materialized (e.g. by an enclosing block), are neither loaded nor released.
    In particular, a nested block does not reload the parameters, which would discard the values
    written since they were loaded.
    """

    def __init__(self, *modules: torch.nn.Module):
        self.modules = modules
        self.materialized = []

    def __enter__(self):
        for module in self.modules:
            if hasattr(module, 'allocate_params') and any(p.is_meta for p in module.parameters()):
                module.allocate_params(module)
                hooks = [
                    m._hf_hook
                    for m in module.modules()
                    if getattr(getattr(m, '_hf_hook', None), 'offload', False)]
                for hook in hooks:
                    hook.offload = False
                self.materialized.append((module, hooks))
        return self

    def __exit__(self, type, value, traceback):
        for module, hooks in reversed(self.materialized):
            for hook in hooks:
                hook.offload = True
            if hasattr(module, 'offload_params'):
                module.offload_params(module)
        self.materialized = []


def compute_channel_view_shape(tensor: torch.Tensor, channel_dim: int):
    broadcast_shape = [1] * len(tensor.size())
    broadcast_shape[channel_dim] = -1
    return tuple(broadcast_shape)


@brevitas.jit.script
def float_internal_scale(
        x: torch.Tensor,
        mantissa_bit_width: torch.Tensor,
        fp_internal_scale_min: torch.Tensor,
        eps: float) -> torch.Tensor:

    internal_scale = floor_ste(torch.log2(torch.abs(x) + eps)) - mantissa_bit_width
    internal_scale = torch.clamp_min(internal_scale, fp_internal_scale_min)
    internal_scale = torch.exp2(internal_scale)
    return internal_scale


@brevitas.jit.ignore
def padding_to_multiple(x: torch.Tensor, dim_to_expand: int, dim_multiple: int) -> torch.Tensor:
    # Given a tensor X, compute the padding along dim_multiple so that new dimension is a multiple of dim_multiple
    dim_to_expand = dim_to_expand % x.dim()
    padding_size = (-x.shape[dim_to_expand]) % dim_multiple
    # Eager fast path: when already a multiple, return as-is with no allocation. The
    # `and` short-circuits under Dynamo, so the symbolic `padding_size == 0` comparison
    # is never evaluated during tracing and cannot force a symbolic-to-bool conversion.
    if not brevitas.is_dynamo_compiling() and padding_size == 0:
        return x
    # Exact-size allocation cannot be traced when the symbolic modulo-derived padding
    # dimension may be zero. Over-pad by a fixed positive block, then narrow to size.
    padding_shape = [
        dim_multiple if dim == dim_to_expand else size for dim, size in enumerate(x.shape)]
    padding = x.new_zeros(padding_shape)
    padded = torch.cat((x, padding), dim=dim_to_expand)
    output_size = x.shape[dim_to_expand] + padding_size
    return torch.narrow(padded, dim_to_expand, 0, output_size)


def pad_to_dim(tensor: torch.Tensor, dim_to_expand: int, new_dim: int) -> torch.Tensor:
    # Given a tensor X, compute the padding along dim_to_expand so that we match the desired new_dim
    current_dim = tensor.shape[dim_to_expand]
    pad_size = int(new_dim - current_dim)
    pad_dim = len(tensor.data.shape) * 2
    pad_tensor = [0] * pad_dim
    pad_tensor[dim_to_expand * 2] = pad_size
    pad_tensor = list(reversed(pad_tensor))
    new_tensor = torch.nn.functional.pad(tensor, pad_tensor)
    return new_tensor


def is_broadcastable(tensor, other):
    for a, b in zip(tensor[::-1], other[::-1]):
        if a == 1 or b == 1 or a == b:
            pass
        else:
            return False
    return True


def torch_dtype(dtype):

    def decorator(fn):

        @wraps(fn)
        def wrapped_fn(*args, **kwargs):
            cur_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(dtype)
                fn(*args, **kwargs)
            finally:
                torch.set_default_dtype(cur_dtype)

        return wrapped_fn

    return decorator


def init_process_group(backend: str = "nccl") -> None:
    # Verify if the script was launched with torch_elastic
    if dist.is_torchelastic_launched():
        # If that is the case, initialize the default process group
        dist.init_process_group(backend=backend)
