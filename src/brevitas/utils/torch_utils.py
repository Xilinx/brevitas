# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
from functools import wraps
from typing import List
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


def _kth_from_end(x: torch.Tensor,
                  n: int,
                  dim: int,
                  largest: bool,
                  min_chunk_size: int = 1048576) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the n-th largest (or smallest) values along ``dim``, with ``dim`` kept.

    The search runs on one chunk at a time, since topk needs several times the memory of its input.
    """
    chunk_size = max(min_chunk_size, 16 * n)
    values_list: List[torch.Tensor] = []
    indices_list: List[torch.Tensor] = []
    start = 0
    for chunk in x.split(chunk_size, dim=dim):
        size = chunk.size(dim)
        values, indices = torch.topk(chunk, min(n, size), dim=dim, largest=largest)
        values_list.append(values)
        indices_list.append(indices + start)
        start += size
    values, indices = torch.topk(torch.cat(values_list, dim=dim), n, dim=dim, largest=largest)
    last = indices.narrow(dim, n - 1, 1)
    return values.narrow(dim, n - 1, 1), torch.cat(indices_list, dim=dim).gather(dim, last)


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
    dim = -1 if dim is None else dim
    size = x.size(dim) if x.dim() > 0 else 1
    num_smallest, num_largest = k, size - k + 1
    # Percentiles close to 0 or 100 are within a few values of an end of the sorted tensor. Finding
    # only those values with topk is several times faster than partitioning the whole tensor.
    if 0 < min(num_smallest, num_largest) <= size // 64:
        x, indices = _kth_from_end(
            x, min(num_smallest, num_largest), dim=dim, largest=num_largest < num_smallest)
        if not keepdim:
            x, indices = x.squeeze(dim), indices.squeeze(dim)
    else:
        x, indices = torch.kthvalue(x, k, dim=dim, keepdim=keepdim)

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
    execution device; on exit, also on early returns and exceptions, their current values are
    written back to the offloaded copy and released.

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
                self.materialized.append(module)
        return self

    def __exit__(self, type, value, traceback):
        for module in reversed(self.materialized):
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
