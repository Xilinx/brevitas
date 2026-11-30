# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from collections import defaultdict
import contextlib
from dataclasses import dataclass
from dataclasses import field
import operator
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Type
from typing import Union
import warnings
import weakref

from packaging import version
import torch
from torch import nn
from torch import Tensor
from torch.nn.utils.parametrize import is_parametrized
from torch.nn.utils.parametrize import ParametrizationList
from torch.nn.utils.parametrize import register_parametrization
from torch.nn.utils.parametrize import remove_parametrizations
from torch.overrides import TorchFunctionMode
from torch.utils.hooks import RemovableHandle

from brevitas import torch_version
from brevitas.nn import QuantIdentity
from brevitas.nn.mixin.parameter import QuantWeightMixin
from brevitas.quant_tensor import _unpack_quant_tensor
from brevitas.quant_tensor import QuantTensor
from brevitas.utils.parametrization_utils import RotationWeightParametrization

# Runtime quantization for calls to torch functional operators.

__all__ = [
    'FunctionalQuantState',
    'functional_quantization_mode',
    'grouped_mm_functions',
    'prepare_functional_quantization',
    'remove_functional_quantization']

QuantResolverResult = Optional[Union[Type, Tuple[Optional[Type], Dict[str, Any]]]]
QuantResolver = Callable[[nn.Module, str, int], QuantResolverResult]
QuantResolvable = Optional[Union[Type, QuantResolver]]
QuantSpecElement = Union[QuantResolvable, Tuple[QuantResolvable, Dict[str, Any]]]
QuantSpecType = Union[QuantSpecElement, Tuple[QuantSpecElement, ...]]


@dataclass(frozen=True)
class _ParameterView:
    owner: Tuple[nn.Module, str]
    selector_dim: Optional[int] = None
    selector: Any = None
    selector_is_scalar: Optional[bool] = None
    transposes: Tuple[Tuple[int, int], ...] = ()
    reason: Optional[str] = None


_SELECT_FUNCTIONS = (operator.getitem, torch.Tensor.__getitem__)
_TRANSPOSE_FUNCTIONS = (torch.transpose, torch.Tensor.transpose)


def _grouped_mm_key(*args, **kwargs):
    raise RuntimeError('The canonical grouped-MM key must never be executed.')


def grouped_mm_functions() -> Tuple[Callable, ...]:
    """Return grouped-MM callables available in the current Torch/Transformers runtime."""
    functions = []
    for owner, name in ((torch, '_grouped_mm'), (torch.nn.functional, 'grouped_mm')):
        func = getattr(owner, name, None)
        if func is not None:
            functions.append(func)
    for namespace, name in (('aten', '_grouped_mm'), ('transformers', 'grouped_mm_fallback')):
        try:
            packet = getattr(getattr(torch.ops, namespace), name)
            # Accessing an unknown torch.ops attribute creates a placeholder packet.
            if packet._schemas:
                functions.append(packet)
                default = getattr(packet, 'default', None)
                if default is not None:
                    functions.append(default)
        except (AttributeError, RuntimeError):
            pass
    return tuple(dict.fromkeys(functions))


def _canonical_function(func: Callable) -> Callable:
    return _grouped_mm_key if any(
        func is candidate for candidate in grouped_mm_functions()) else func


_CONTAINER_NAME = '_functional_quantizers'
_STATE_NAME = '_functional_quantization_state'
_MISSING = object()


def _rotation_parametrized(module: nn.Module, name: str) -> bool:
    """Only known rotation chains can safely precede functional weight quantization."""
    if not is_parametrized(module, name):
        return False
    items = getattr(module.parametrizations, name)
    return all(isinstance(item, RotationWeightParametrization) for item in items)


def _original_parameter(module: nn.Module, name: str) -> Tensor:
    if is_parametrized(module, name):
        return getattr(module.parametrizations, name).original
    return getattr(module, name)


def _remove_functional_parametrization(module: nn.Module, name: str) -> None:
    """Remove our final parametrization without removing an earlier rotation."""
    items = getattr(module.parametrizations, name)
    if not isinstance(items[-1], _QuantParametrization):
        return
    if len(items) == 1:
        remove_parametrizations(module, name, leave_parametrized=False)
    else:
        del items[-1]


_PARAMETER_DISPATCH_FUNCTIONS = {
    _grouped_mm_key,
    torch.nn.functional.linear,
    torch.bmm,
    torch.matmul,
    torch.Tensor.matmul,
    torch.Tensor.__matmul__}
_FUNCTION_ARGUMENT_NAMES = {
    torch.nn.functional.linear: ('input', 'weight', 'bias'),
    torch.bmm: ('input', 'mat2'),
    torch.matmul: ('input', 'other'),
    torch.nn.functional.conv1d: ('input', 'weight', 'bias'),
    torch.nn.functional.conv2d: ('input', 'weight', 'bias'),
    torch.nn.functional.conv3d: ('input', 'weight', 'bias'),
    torch.nn.functional.conv_transpose1d: ('input', 'weight', 'bias'),
    torch.nn.functional.conv_transpose2d: ('input', 'weight', 'bias'),
    torch.nn.functional.conv_transpose3d: ('input', 'weight', 'bias'),}
_FUNCTION_ARGUMENT_NAMES[torch.Tensor.__matmul__] = ('input', 'other')
_FUNCTION_ARGUMENT_NAMES[torch.Tensor.matmul] = ('input', 'other')
if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
    _FUNCTION_ARGUMENT_NAMES[torch.nn.functional.scaled_dot_product_attention] = (
        'query', 'key', 'value')
_FUNCTION_ARGUMENT_NAMES[_grouped_mm_key] = (('input', 'self', 'mat_a'),
                                             ('weight', 'mat2', 'mat_b'),
                                             'offs',
                                             'bias',
                                             'out_dtype')


def _is_di_kwargs_pair(element: Any) -> bool:
    """Return whether an element is a ``(quantizer, di_kwargs)`` pair."""
    return isinstance(element, tuple) and len(element) == 2 and isinstance(element[1], dict)


def _parse_quant_map(quant_map: Dict[Callable, QuantSpecType]) -> Dict[Callable, List[Any]]:
    """Normalize each function specification to a positional list."""
    parsed = {}
    for func, spec in quant_map.items():
        func = _canonical_function(func)
        normalized = list(spec) if isinstance(spec, tuple) and not _is_di_kwargs_pair(spec) else [
            spec]
        if func in parsed and parsed[func] != normalized:
            raise ValueError('Grouped-MM aliases must use the same functional quantization spec.')
        parsed[func] = normalized
    return parsed


def _split_spec_element(element: Any) -> Tuple[QuantResolvable, Dict[str, Any]]:
    """Split a specification element into a quantizer and DI overrides."""
    if _is_di_kwargs_pair(element):
        return element[0], dict(element[1])
    return element, {}


def _resolve_spec(element: Any, module: nn.Module, module_name: str,
                  index: int) -> Tuple[Optional[Type], Dict[str, Any]]:
    """Resolve a class, ``None``, or resolver callable for one call site."""
    if element is _MISSING:
        return None, {}
    quantizer, di_kwargs = _split_spec_element(element)
    if quantizer is None or isinstance(quantizer, type):
        return quantizer, di_kwargs
    if not callable(quantizer):
        raise TypeError(f'Invalid functional quantizer spec {quantizer!r}.')
    resolved_quantizer, resolved_di_kwargs = _split_spec_element(
        quantizer(module, module_name, index))
    if resolved_quantizer is not None and not isinstance(resolved_quantizer, type):
        raise TypeError(
            'Functional quantizer resolvers must return a quantizer class, '
            '(quantizer class, DI kwargs), or None.')
    return resolved_quantizer, {**di_kwargs, **resolved_di_kwargs}


def _module_key(
        module_name: str,
        func: Callable,
        function_index: int,
        index: int,
        arg_idx: int,
        weight: bool = False) -> str:
    # ModuleDict names must not contain dots. The configured function ordinal makes
    # same-named callables distinct without process-specific object IDs.

    """Create a deterministic ``ModuleDict`` key for a call-site quantizer."""
    safe_module = module_name.replace('.', '__') or 'root'
    func_name = getattr(func, '__name__', 'function')
    suffix = f'_arg{arg_idx}_wq' if weight else ('' if arg_idx == 0 else f'_arg{arg_idx}')
    return f'_fq_{safe_module}_{func_name}_{function_index}_{index}{suffix}'


def _logical_arguments(
        func: Callable, args: Tuple[Any, ...],
        kwargs: Dict[str, Any]) -> Tuple[List[Tuple[int, Any, Callable[[Any], None]]], List[Any]]:
    """Return positional and known keyword tensor slots with write-back callbacks."""
    values = list(args)
    slots = []
    names = _FUNCTION_ARGUMENT_NAMES.get(func, ())
    for index, value in enumerate(values):
        slots.append(
            (index, value, lambda replacement, index=index: values.__setitem__(index, replacement)))
    for index in range(len(values), len(names)):
        aliases = names[index] if isinstance(names[index], tuple) else (names[index],)
        name = next((alias for alias in aliases if alias in kwargs), None)
        if name is not None:
            slots.append((
                index,
                kwargs[name],
                lambda replacement,
                name=name: kwargs.__setitem__(name, replacement)))
    return slots, values


class _WeightQuantHolder(nn.Module):
    """Adapter exposing explicitly configured operation metadata to weight solvers."""

    def __init__(self, weight: Tensor, output_channel_dim: int) -> None:
        """Expose a weight and explicit output channel dimension to a proxy."""
        super().__init__()
        self.weight = weight
        self.bias = None
        self.output_channel_dim = output_channel_dim
        self.out_channels = weight.shape[output_channel_dim]


class _QuantParametrization(nn.Module):

    def __init__(self, state: 'FunctionalQuantState', proxy: nn.Module) -> None:
        """Store the mode state and proxy that quantize a parameter on demand."""
        super().__init__()
        self._state = state
        self.proxy = proxy

    def forward(self, value: Tensor) -> Tensor:
        """Return the original parameter or its quantized proxy output."""
        if not self._state.enabled:
            return value
        return self.proxy(value)


@dataclass
class _PreparedArgument:
    quantizer_key: str


@dataclass
class _PreparedCall:
    arguments: Dict[int, _PreparedArgument] = field(default_factory=dict)


@dataclass
class _DiscoveredArgument:
    quant_class: Optional[Type]
    di_kwargs: Dict[str, Any]
    parameter_owner: Optional[Tuple[nn.Module, str]] = None
    fallback_quant_class: Optional[Type] = None
    fallback_di_kwargs: Dict[str, Any] = field(default_factory=dict)
    example_device: Optional[torch.device] = None
    parameter_view_selector_dim: Optional[int] = None
    parameter_view_full_owner: bool = False


@dataclass
class _OwnerPlan:
    quant_class: Type
    di_kwargs: Dict[str, Any]
    quantizer_key: str
    # Every module attribute holding this parameter; tied owners share one parametrization.
    owners: Tuple[Tuple[nn.Module, str], ...]
    error: Optional[str] = None


class FunctionalQuantState:
    """Prepared functional quantization state.

    Quantizer modules remain registered on the model after a mode exits. Call
    :meth:`cleanup` or :func:`remove_functional_quantization` to remove them.
    """

    def __init__(self, model: nn.Module, quant_map: Dict[Callable, QuantSpecType]) -> None:
        """Attach the retained quantizer container and initialize prepared state."""
        self.model = model
        self.quant_map = quant_map
        self.specs = _parse_quant_map(quant_map)
        self.function_indices = {func: index for index, func in enumerate(self.specs)}
        self.calls: Dict[Tuple[str, Callable, int], _PreparedCall] = {}
        # (call key, argument index) -> (owner, selector dimension, proxy keys, full owner)
        self.parameter_view_quantizers: Dict[
            Tuple[Tuple[str, Callable, int], int],
            Tuple[Tuple[nn.Module, str], int, Tuple[str, ...], bool],] = {}
        self.registered_parametrizations: List[Tuple[nn.Module, str]] = []
        self.parametrizations_removed = False
        self.enabled = False
        self._closed = False
        if hasattr(model, _CONTAINER_NAME):
            raise RuntimeError(
                'Model already has functional quantizers. Clean up its existing state first.')
        model.add_module(_CONTAINER_NAME, nn.ModuleDict())
        object.__setattr__(model, _STATE_NAME, self)

    @property
    def quantizers(self) -> nn.ModuleDict:
        """Return the model-owned registry of prepared quantizer modules."""
        return getattr(self.model, _CONTAINER_NAME)

    @property
    def quantized_parameters(self) -> set[str]:
        """Names of parameters quantized through owner parametrizations."""
        names = set()
        # Keep duplicates so every tied owner is reported, not only the first.
        for name, _ in self.model.named_parameters(remove_duplicate=False):
            if '.original' not in name:
                continue
            names.add(name.replace('parametrizations.', '').rsplit('.original', 1)[0])
        return names

    def remove_parametrizations(self) -> None:
        """Remove functional weight parametrizations and restore original parameters."""
        had_parametrizations = bool(self.registered_parametrizations)
        for owner, name in reversed(self.registered_parametrizations):
            _remove_functional_parametrization(owner, name)
        self.registered_parametrizations.clear()
        self.parametrizations_removed |= had_parametrizations

    def cleanup(self) -> None:
        """Remove all functional quantization mutations from the model."""
        if self._closed:
            return
        self.enabled = False
        self.remove_parametrizations()
        if hasattr(self.model, _CONTAINER_NAME):
            delattr(self.model, _CONTAINER_NAME)
        if getattr(self.model, _STATE_NAME, None) is self:
            delattr(self.model, _STATE_NAME)
        self.calls.clear()
        self.parameter_view_quantizers.clear()
        self._closed = True

    def _assert_open(self) -> None:
        """Raise if this state was already cleaned up."""
        if self._closed:
            raise RuntimeError('Functional quantization state has been cleaned up.')
        if self.parametrizations_removed:
            raise RuntimeError(
                'Functional weight parametrizations have been removed; prepare a new state.')


class _HookedMode(TorchFunctionMode):

    def __init__(self, state: FunctionalQuantState) -> None:
        """Initialize interception state shared by preparation and application."""
        super().__init__()
        self.state = state
        self.model = state.model
        self.module_stack: List[Tuple[str, nn.Module]] = []
        self.counters = defaultdict(lambda: defaultdict(int))
        self.hooks: List[RemovableHandle] = []
        self.parameter_owners: Dict[int, Tuple[nn.Module, str]] = {}
        self.parameter_views: Dict[int, Tuple[weakref.ReferenceType, Any]] = {}
        self.tied_owners: Dict[int, List[Tuple[nn.Module, str]]] = {}

    def _attach_hooks(self) -> None:
        """Attach hooks that maintain the active module stack and counters."""
        excluded = set(self.state.quantizers.modules())
        for name, module in self.model.named_modules():
            if module in excluded or isinstance(module, _QuantParametrization):
                continue
            self.hooks.append(module.register_forward_pre_hook(self._pre_hook(name)))
            self.hooks.append(module.register_forward_hook(self._post_hook(name), always_call=True))
        # Rotation returns a new tensor, so its parameter provenance cannot be
        # recovered from Tensor._base. Record it at the parametrization boundary.
        for module in self.model.modules():
            for name in getattr(module, 'parametrizations', {}):
                items = getattr(module.parametrizations, name)
                if any(isinstance(item, RotationWeightParametrization) for item in items):
                    self.hooks.append(
                        items.register_forward_hook(self._parametrized_output_hook(module, name)))
        self.hooks.append(self.model.register_forward_hook(self._reset_hook, always_call=True))

    def _parametrized_output_hook(self, module: nn.Module, name: str) -> Callable:

        def hook(_items, _args, output):
            if not isinstance(output, QuantTensor):
                self._record_view(output, _ParameterView(owner=(module, name)))

        return hook

    def _remove_hooks(self) -> None:
        """Remove managed hooks and discard transient forward state."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.module_stack.clear()
        self.counters.clear()
        self.parameter_views.clear()
        self.parameter_owners.clear()
        self.tied_owners.clear()

    def _pre_hook(self, name: str) -> Callable:
        """Create a pre-hook that resets and records each managed forward root."""

        def hook(module: nn.Module, args: Tuple[Any, ...]) -> None:
            if not self.module_stack:
                self.counters.clear()
            self.module_stack.append((name, module))

        return hook

    def _post_hook(self, name: str) -> Callable:
        """Create an always-call hook that removes a completed module entry."""

        def hook(module: nn.Module, args: Tuple[Any, ...], output: Any) -> None:
            if self.module_stack and self.module_stack[-1][0] == name:
                self.module_stack.pop()

        return hook

    def _reset_hook(self, module: nn.Module, args: Tuple[Any, ...], output: Any) -> None:
        """Clear per-forward state after the top-level model invocation."""
        self.module_stack.clear()
        self.counters.clear()
        self.parameter_views.clear()

    def _owner_matches(self, owner: Tuple[nn.Module, str], tensor: Tensor) -> bool:
        """Return whether an owner still refers to the exact parameter tensor."""
        module, name = owner
        # Parametrized attributes expose a transformed value; provenance tracks
        # the original parameter stored in the ParametrizationList.
        if is_parametrized(module, name):
            current = getattr(module.parametrizations, name).original
        else:
            current = getattr(module, name, None)
        return current is tensor

    def _lookup_view(self, value: Tensor) -> Optional[_ParameterView]:
        """Resolve provenance using the current owner and view maps."""
        # Prefer explicitly tracked operations, which preserve selection and
        # transpose history that cannot be reconstructed from `_base` alone.
        entry = self.parameter_views.get(id(value))
        if entry is not None:
            tracked_value_ref, parameter_view = entry
            # IDs can be reused after a tensor is collected, so dereference the
            # weak reference before accepting this provenance entry.
            tracked_value = tracked_value_ref()
            if tracked_value is value:
                return parameter_view
            self.parameter_views.pop(id(value), None)

        # A direct parameter has no recorded view operations.
        owner = self.parameter_owners.get(id(value))
        if owner is not None and self._owner_matches(owner, value):
            return _ParameterView(owner=owner)
        if owner is not None:
            self.parameter_owners.pop(id(value), None)

        # Fall back to the view chain only to identify unsupported derivations.
        # Those remain parameter-derived, but must not be treated as direct.
        base = getattr(value, '_base', None)
        visited = set()
        while base is not None and id(base) not in visited:
            visited.add(id(base))
            entry = self.parameter_views.get(id(base))
            if entry is not None:
                tracked_value_ref, parameter_view = entry
                tracked_value = tracked_value_ref()
                if tracked_value is base:
                    return parameter_view
                self.parameter_views.pop(id(base), None)
            owner = self.parameter_owners.get(id(base))
            if owner is not None and self._owner_matches(owner, base):
                return _ParameterView(owner=owner, reason='untracked parameter view')
            if owner is not None:
                self.parameter_owners.pop(id(base), None)
            base = getattr(base, '_base', None)
        return None

    def _resolve_view(self, value: Tensor) -> Optional[_ParameterView]:
        """Resolve provenance and refresh owner identities after parameter replacement."""
        view = self._lookup_view(value)
        if view is not None:
            return view

        base = value
        visited = set()
        while getattr(base, '_base', None) is not None and id(base) not in visited:
            visited.add(id(base))
            base = base._base
        if isinstance(base, nn.Parameter):
            # Offload hooks and model code can replace a parameter after the
            # owner map was built. Refresh once, then repeat the same lookup.
            self._build_parameter_owners()
            return self._lookup_view(value)
        return view

    def _record_view(self, value: Tensor, view: _ParameterView) -> None:
        self.parameter_views[id(value)] = (weakref.ref(value), view)

    def _track_parameter_view(
            self, func: Callable, args: Tuple[Any, ...], kwargs: Dict[str, Any],
            output: Any) -> None:
        """Propagate the deliberately small parameter-view subset we support."""
        source = args[0] if args else kwargs.get('input')
        if not isinstance(output, Tensor) or not isinstance(source, Tensor):
            return
        view = self._resolve_view(source)
        if view is None:
            return

        def unsupported(reason: str) -> None:
            self._record_view(output, _ParameterView(owner=view.owner, reason=reason))

        if view.reason is not None:
            self._record_view(output, view)
            return
        if func in _SELECT_FUNCTIONS:
            index = args[1] if len(args) > 1 else kwargs.get('index')
            if isinstance(index, tuple):
                unsupported('tuple indexing')
                return
            # MoE stores experts on one leading axis. PyTorch has already
            # validated the index, so retain its scalar/advanced semantics.
            if view.selector_dim is not None or view.transposes:
                unsupported('selection after another view operation')
                return
            if not isinstance(index, (int, Tensor)):
                unsupported('unsupported indexing')
                return
            selector_is_scalar = (
                isinstance(index, int) and not isinstance(index, bool) or
                isinstance(index, Tensor) and index.dim() == 0 and output.dim() == source.dim() - 1)
            if isinstance(index, Tensor):
                index = index.detach().clone()
            self._record_view(
                output,
                _ParameterView(
                    owner=view.owner,
                    selector_dim=0,
                    selector=index,
                    selector_is_scalar=selector_is_scalar))
            return
        if func in _TRANSPOSE_FUNCTIONS:
            dim0 = args[1] if len(args) > 1 else kwargs.get('dim0')
            dim1 = args[2] if len(args) > 2 else kwargs.get('dim1')
            rank = source.dim()
            dim0 = dim0 if dim0 >= 0 else rank + dim0
            dim1 = dim1 if dim1 >= 0 else rank + dim1
            self._record_view(
                output,
                _ParameterView(
                    owner=view.owner,
                    selector_dim=view.selector_dim,
                    selector=view.selector,
                    selector_is_scalar=view.selector_is_scalar,
                    transposes=view.transposes + ((dim0, dim1),)))

    def _build_parameter_owners(self) -> None:
        """Map each parameter to a canonical owner and to all of its tied owners."""
        self.parameter_owners.clear()
        self.tied_owners.clear()
        excluded = set(self.state.quantizers.modules())
        for _, module in self.model.named_modules():
            if module in excluded or isinstance(module, ParametrizationList):
                continue
            # Keep duplicates: one module can hold the same parameter under several names.
            parameters = list(module.named_parameters(recurse=False, remove_duplicate=False))
            parameters += [(name, getattr(module.parametrizations, name).original)
                           for name in getattr(module, 'parametrizations', {})]
            for name, parameter in parameters:
                # The first owner in module order is canonical, so preparation and later
                # modes resolve every tied use to the same owner plan.
                self.parameter_owners.setdefault(id(parameter), (module, name))
                self.tied_owners.setdefault(id(parameter), []).append((module, name))

    def _spec_for(self, func: Callable, arg_idx: int, is_parameter: bool) -> Any:
        """Select the effective specification for an argument at a call site."""
        specs = self.state.specs[func]
        if func in _PARAMETER_DISPATCH_FUNCTIONS and len(specs) == 3:
            if arg_idx == 0:
                return specs[2] if is_parameter else specs[0]
            if arg_idx == 1:
                return specs[2] if is_parameter else specs[1]
            return _MISSING
        if arg_idx < len(specs):
            return specs[arg_idx]
        # The task requires a missing second runtime spec to reuse argument zero.
        if arg_idx == 1 and not is_parameter and specs:
            return specs[0]
        return _MISSING

    def _add_quantizer(self, key: str, quantizer: nn.Module) -> None:
        """Register a newly prepared quantizer under a collision-free key."""
        if key in self.state.quantizers:
            raise RuntimeError(f'Duplicate functional quantizer key {key}.')
        self.state.quantizers[key] = quantizer

    def _create_activation(
            self, quant_class: Type, di_kwargs: Dict[str, Any], device: torch.device) -> nn.Module:
        """Create an activation quantizer on the observed tensor device."""
        quant_injector = quant_class.let(**di_kwargs) if di_kwargs else quant_class
        quantizer = QuantIdentity(act_quant=quant_injector, return_quant_tensor=True)
        quantizer.train(self.model.training)
        return quantizer.to(device)

    def _create_weight(
            self, quant_class: Type, di_kwargs: Dict[str, Any], value: nn.Parameter) -> nn.Module:
        # Per-channel/groupwise operations must override this explicitly. A scalar
        # weight quantizer keeps the standard linear-layout default.

        """Create a weight proxy using explicit functional-operation metadata."""
        output_channel_dim = di_kwargs.get('output_channel_dim', 0)
        holder = _WeightQuantHolder(value, output_channel_dim)
        quant_injector = quant_class.let(**di_kwargs) if di_kwargs else quant_class.let()
        return quant_injector.proxy_class(holder, quant_injector).to(value.device)


class _FunctionalQuantBuilder(_HookedMode):

    def __init__(self, state: FunctionalQuantState) -> None:
        """Initialize a builder that discovers calls before parametrizing owners."""
        super().__init__(state)
        self.discovered_calls: Dict[Tuple[str, Callable, int], Dict[int, _DiscoveredArgument]] = {}
        self.owner_plans: Dict[Tuple[nn.Module, str], _OwnerPlan] = {}

    def _owner_quant_kwargs(
            self,
            owner: Tuple[nn.Module, str],
            view: Optional[_ParameterView],
            di_kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
        """Validate and normalize owner-level weight quantizer configuration."""
        owner_di_kwargs = dict(di_kwargs)
        owner_value = getattr(owner[0], owner[1], None)
        if not isinstance(owner_value, nn.Parameter) and not _rotation_parametrized(*owner):
            return owner_di_kwargs, 'its owner attribute is not an unparametrized Parameter'

        required = ('output_channel_dim', 'group_dim')
        if view is not None and view.reason is not None:
            return owner_di_kwargs, view.reason
        if view is not None and (view.selector_dim is not None or view.transposes):
            missing = [name for name in required if name not in owner_di_kwargs]
            if missing:
                return owner_di_kwargs, (
                    'parameter-derived views require the weight quantizer to declare owner-level '
                    f"{', '.join(missing)}")

        # Match _create_weight's default so explicit and implicit axis 0 compare equal across uses.
        owner_di_kwargs.setdefault('output_channel_dim', 0)
        axes = []
        owner_dim = owner_value.dim()
        for name in required:
            if name not in owner_di_kwargs:
                continue
            axis = owner_di_kwargs[name]
            if not isinstance(axis, int) or isinstance(axis,
                                                       bool) or not -owner_dim <= axis < owner_dim:
                return owner_di_kwargs, f'{name} is not a valid owner axis'
            axis = axis if axis >= 0 else owner_dim + axis
            owner_di_kwargs[name] = axis
            axes.append(axis)
        if len(axes) == 2 and axes[0] == axes[1]:
            return owner_di_kwargs, (
                'output_channel_dim and group_dim must refer to different owner axes')
        return owner_di_kwargs, None

    def _fallback_spec_for(self, func: Callable, arg_idx: int) -> Any:
        """Select an unambiguous runtime spec for failed owner quantization."""
        specs = self.state.specs[func]
        if func in _PARAMETER_DISPATCH_FUNCTIONS and len(specs) == 3 and arg_idx < 2:
            return specs[arg_idx]
        return _MISSING

    def _discover_argument(
            self, name: str, module: nn.Module, func: Callable, index: int, arg_idx: int,
            value: Tensor) -> Optional[_DiscoveredArgument]:
        """Classify one operand and record any owner-level weight requirement."""
        view = self._resolve_view(value)
        owner = view.owner if view is not None else None
        spec = self._spec_for(func, arg_idx, owner is not None)
        quant_class, di_kwargs = _resolve_spec(spec, module, name, index)
        if quant_class is None:
            return None
        if owner is None:
            return _DiscoveredArgument(quant_class, di_kwargs)

        fallback_spec = self._fallback_spec_for(func, arg_idx)
        fallback_quant_class, fallback_di_kwargs = _resolve_spec(fallback_spec, module, name, index)
        owner_value = getattr(owner[0], owner[1], None)
        selector_dim = None
        if isinstance(view, _ParameterView) and view.reason is None:
            selector_dim = view.selector_dim
            if selector_dim is None and func is _grouped_mm_key and owner_value.dim() >= 3:
                selector_dim = 0
        if selector_dim is not None:
            return _DiscoveredArgument(
                quant_class=quant_class,
                di_kwargs=di_kwargs,
                parameter_owner=owner,
                fallback_quant_class=fallback_quant_class,
                fallback_di_kwargs=fallback_di_kwargs,
                example_device=value.device,
                parameter_view_selector_dim=selector_dim,
                parameter_view_full_owner=view.selector_dim is None)

        owner_di_kwargs, error = self._owner_quant_kwargs(owner, view, di_kwargs)
        owner_parameter = _original_parameter(*owner)
        owners = tuple(self.tied_owners.get(id(owner_parameter), [owner]))
        if any(is_parametrized(tied_module, attr) and not _rotation_parametrized(tied_module, attr)
               for tied_module,
               attr in owners):
            error = 'the owner is already parametrized'
        if len(owners) > 1 and any(_rotation_parametrized(*tied_owner) for tied_owner in owners):
            error = 'tied owners with rotations require independent quantizers'
        if any(isinstance(tied_module, QuantWeightMixin) and attr == 'weight' and
               tied_module.weight_quant.is_quant_enabled for tied_module,
               attr in owners):
            error = 'a tied owner already quantizes it through its Brevitas weight quantizer'

        quantizer_key = _module_key(
            name, func, self.state.function_indices[func], index, arg_idx, weight=True)
        plan = self.owner_plans.get(owner)
        if plan is None:
            self.owner_plans[owner] = _OwnerPlan(
                quant_class=quant_class,
                di_kwargs=owner_di_kwargs,
                quantizer_key=quantizer_key,
                owners=owners,
                error=error)
        elif plan.error is None:
            if error is not None:
                plan.error = error
            elif plan.quant_class is not quant_class or plan.di_kwargs != owner_di_kwargs:
                plan.error = 'the owner is used with incompatible quantizers or matrix layouts'
        return _DiscoveredArgument(
            quant_class,
            owner_di_kwargs,
            owner,
            fallback_quant_class,
            fallback_di_kwargs,
            value.device)

    def _discover_call(
            self,
            name: str,
            module: nn.Module,
            func: Callable,
            actual_func: Callable,
            index: int,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any]) -> Any:
        """Record operand provenance and requirements without mutating the model."""
        slots, values = _logical_arguments(func, args, kwargs)
        call_key = (name, func, index)
        discovered = self.discovered_calls.setdefault(call_key, {})
        call = self.state.calls.setdefault(call_key, _PreparedCall())
        for arg_idx, value, replace in slots:
            if not isinstance(value, Tensor) or isinstance(value, QuantTensor):
                continue
            argument = self._discover_argument(name, module, func, index, arg_idx, value)
            if argument is not None:
                discovered[arg_idx] = argument
                if argument.parameter_owner is None:
                    key = _module_key(name, func, self.state.function_indices[func], index, arg_idx)
                    quantizer = self._create_activation(
                        argument.quant_class, argument.di_kwargs, value.device)
                    self._add_quantizer(key, quantizer)
                    call.arguments[arg_idx] = _PreparedArgument(key)
                    replace(quantizer(value))
        return actual_func(*tuple(values), **kwargs)

    def _register_owner_quantizers(self) -> None:
        """Finalize owner parametrizations and unsupported-view fallback mappings."""
        selected_owners = {
            argument.parameter_owner
            for arguments in self.discovered_calls.values()
            for argument in arguments.values()
            if argument.parameter_view_selector_dim is not None}
        if selected_owners.intersection(self.owner_plans):
            raise ValueError(
                'A parameter cannot use owner and per-selector functional quantization in the same model.'
            )
        for owner, plan in self.owner_plans.items():
            owner_module, owner_name = owner
            if plan.error is not None:
                warnings.warn(
                    f"Parameter-derived operand '{owner_name}' on {type(owner_module).__name__} "
                    f"cannot be owner-quantized because {plan.error}; falling back to runtime "
                    "activation quantization when configured.",
                    UserWarning)
                continue
            parameter = _original_parameter(owner_module, owner_name)
            proxy = self._create_weight(plan.quant_class, plan.di_kwargs, parameter)
            self._add_quantizer(plan.quantizer_key, proxy)
            # Tied owners share one parametrization, so every read of the shared parameter
            # returns the same quantized representation.
            parametrization = _QuantParametrization(self.state, proxy)
            for module, name in plan.owners:
                register_parametrization(module, name, parametrization)
                self.state.registered_parametrizations.append((module, name))

        for call_key, arguments in self.discovered_calls.items():
            name, func, index = call_key
            call = self.state.calls[call_key]
            for arg_idx, argument in arguments.items():
                if argument.parameter_owner is None:
                    continue
                if argument.parameter_view_selector_dim is not None:
                    owner_module, owner_name = argument.parameter_owner
                    owner = getattr(owner_module, owner_name)
                    selector_dim = argument.parameter_view_selector_dim
                    kwargs = dict(argument.di_kwargs)
                    keys = []
                    for selector in range(owner.shape[selector_dim]):
                        selected = owner.select(selector_dim, selector)
                        key = f'{_module_key(name, func, self.state.function_indices[func], index, arg_idx, True)}_expert_{selector}'
                        proxy = self._create_weight(argument.quant_class, kwargs, selected)
                        self._add_quantizer(key, proxy)
                        keys.append(key)
                    self.state.parameter_view_quantizers[(call_key, arg_idx)] = (
                        argument.parameter_owner,
                        selector_dim,
                        tuple(keys),
                        argument.parameter_view_full_owner)
                    continue
                owner_plan = self.owner_plans[argument.parameter_owner]
                if owner_plan.error is not None and argument.fallback_quant_class is not None:
                    key = _module_key(name, func, self.state.function_indices[func], index, arg_idx)
                    quantizer = self._create_activation(
                        argument.fallback_quant_class,
                        argument.fallback_di_kwargs,
                        argument.example_device)
                    self._add_quantizer(key, quantizer)
                    call.arguments[arg_idx] = _PreparedArgument(key)

    def _run_forward(
            self, example_inputs: Optional[Tuple[Any, ...]],
            example_kwargs: Optional[Dict[str, Any]]) -> None:
        """Run one hooked preparation forward and reset transient counters."""
        try:
            self._attach_hooks()
            with self, torch.no_grad():
                self.model(*(example_inputs or ()), **(example_kwargs or {}))
        finally:
            self._remove_hooks()

    def build(
            self, example_inputs: Optional[Tuple[Any, ...]],
            example_kwargs: Optional[Dict[str, Any]]) -> FunctionalQuantState:
        """Discover calls once, then register owner and fallback quantizers."""
        self._build_parameter_owners()
        try:
            self._run_forward(example_inputs, example_kwargs)
            self._register_owner_quantizers()
        except Exception:
            self.state.cleanup()
            raise
        return self.state

    def __torch_function__(
            self, func: Callable, types: Tuple[Type, ...], args=(), kwargs=None) -> Any:
        """Create and apply quantizers while discovering each configured call."""
        kwargs = {} if kwargs is None else dict(kwargs)
        if any(isinstance(module, RotationWeightParametrization)
               for _, module in self.module_stack):
            return func(*args, **kwargs)
        if func in _SELECT_FUNCTIONS or func in _TRANSPOSE_FUNCTIONS:
            output = func(*args, **kwargs)
            self._track_parameter_view(func, args, kwargs, output)
            return output
        canonical_func = _canonical_function(func)
        if canonical_func not in self.state.specs or not self.module_stack:
            return func(*args, **kwargs)
        name, module = self.module_stack[-1]
        index = self.counters[name][canonical_func]
        self.counters[name][canonical_func] += 1
        return self._discover_call(name, module, canonical_func, func, index, args, kwargs)


class functional_quantization_mode(_HookedMode):
    """Apply a :class:`FunctionalQuantState` during a model forward/backward."""

    def __init__(
            self,
            state: FunctionalQuantState,
            enabled: bool = True,
            remove_parametrizations_on_exit: bool = False) -> None:
        """Configure application of a prepared state for one context lifetime."""
        state._assert_open()
        super().__init__(state)
        self.enabled = enabled
        self.remove_parametrizations_on_exit = remove_parametrizations_on_exit
        self._previous_enabled = False

    def __enter__(self) -> 'functional_quantization_mode':
        """Enable parametrizations, hooks, and torch-function interception."""
        try:
            self._attach_hooks()
            self._build_parameter_owners()
            self._previous_enabled = self.state.enabled
            self.state.enabled = self.enabled
            return super().__enter__()
        except Exception:
            self._remove_hooks()
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        """Restore mode state and remove hooks after the managed block exits."""
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.state.enabled = self._previous_enabled
            self._remove_hooks()
            if self.remove_parametrizations_on_exit:
                self.state.remove_parametrizations()

    def _unprepared_call_is_passthrough(
            self,
            func: Callable,
            module: nn.Module,
            name: str,
            index: int,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any]) -> bool:
        """Return whether an unseen call has no functional quantization enabled."""
        slots, _ = _logical_arguments(func, args, kwargs)
        for arg_idx, value, _ in slots:
            if not isinstance(value, Tensor) or isinstance(value, QuantTensor):
                continue
            view = self._resolve_view(value)
            is_parameter = isinstance(view, _ParameterView)
            spec = self._spec_for(func, arg_idx, is_parameter)
            quantizer, _ = _resolve_spec(spec, module, name, index)
            if quantizer is not None:
                return False
        return True

    def _expert_bank(
            self, owner: Tuple[nn.Module, str], selector_dim: int, keys: Tuple[str, ...]) -> Tensor:
        """Materialize the independently quantized slices of one expert owner."""
        parameter = getattr(owner[0], owner[1])
        weights = [
            _unpack_quant_tensor(self.state.quantizers[key](parameter.select(selector_dim, index)))
            for index,
            key in enumerate(keys)]
        return torch.stack(weights, selector_dim)

    @staticmethod
    def _replay_transposes(value: Tensor, transposes: Tuple[Tuple[int, int], ...]) -> Tensor:
        """Replay parameter-view transposes after weight quantization."""
        for dim0, dim1 in transposes:
            value = value.transpose(dim0, dim1)
        return value

    def __torch_function__(
            self, func: Callable, types: Tuple[Type, ...], args=(), kwargs=None) -> Any:
        """Route an intercepted call through its prepared argument quantizers."""
        kwargs = {} if kwargs is None else dict(kwargs)
        if any(isinstance(module, RotationWeightParametrization)
               for _, module in self.module_stack):
            return func(*args, **kwargs)
        if func in _SELECT_FUNCTIONS or func in _TRANSPOSE_FUNCTIONS:
            output = func(*args, **kwargs)
            self._track_parameter_view(func, args, kwargs, output)
            return output
        canonical_func = _canonical_function(func)
        if not self.enabled or not self.state.enabled or canonical_func not in self.state.specs or not self.module_stack:
            return func(*args, **kwargs)
        name, _ = self.module_stack[-1]
        index = self.counters[name][canonical_func]
        self.counters[name][canonical_func] += 1
        call = self.state.calls.get((name, canonical_func, index))
        if call is None:
            if self._unprepared_call_is_passthrough(canonical_func,
                                                    self.module_stack[-1][1],
                                                    name,
                                                    index,
                                                    args,
                                                    kwargs):
                return func(*args, **kwargs)
            raise RuntimeError(
                'No prepared quantizer found for this functional call site; ensure example inputs exercise it.'
            )
        slots, values = _logical_arguments(canonical_func, args, kwargs)
        for arg_idx, value, replace in slots:
            selected = self.state.parameter_view_quantizers.get(
                ((name, canonical_func, index), arg_idx))
            if selected is not None:
                owner, selector_dim, keys, full_owner = selected
                view = self._resolve_view(value)
                if (not isinstance(view, _ParameterView) or view.reason is not None or
                        view.owner != owner or
                    (view.selector_dim is not None and view.selector_dim != selector_dim) or
                    (view.selector_dim is None) != full_owner):
                    raise RuntimeError(
                        'Parameter-view operand no longer matches its prepared owner.')
                if view.selector_dim is None:
                    # Grouped-MM receives the full expert bank. Materialize the
                    # independently quantized slices once and preserve its layout.
                    value = self._expert_bank(owner, selector_dim, keys)
                    replace(self._replay_transposes(value, view.transposes))
                    continue
                selector = view.selector
                if not view.selector_is_scalar:
                    bank = self._expert_bank(owner, selector_dim, keys)
                    gathered = bank[selector]
                    replace(self._replay_transposes(gathered, view.transposes))
                    continue
                if isinstance(selector, Tensor):
                    selector = int(selector.item())
                selector = int(selector)
                if selector < 0:
                    selector += len(keys)
                if not 0 <= selector < len(keys):
                    raise RuntimeError('Parameter-view selector is out of range.')
                parameter = getattr(owner[0], owner[1])
                quantized = self.state.quantizers[keys[selector]](
                    parameter.select(selector_dim, selector))
                quantized = _unpack_quant_tensor(quantized)
                replace(self._replay_transposes(quantized, view.transposes))
                continue
            prepared = call.arguments.get(arg_idx)
            if prepared is None or isinstance(value, QuantTensor) or not isinstance(value, Tensor):
                continue
            replace(self.state.quantizers[prepared.quantizer_key](value))
        return func(*tuple(values), **kwargs)

    def checkpoint_context_fn(self) -> Callable[[], Tuple[Any, Any]]:
        """Return a non-reentrant checkpoint ``context_fn`` for recomputation."""
        if torch_version < version.parse('2.1'):
            raise RuntimeError(
                'Functional checkpointing requires PyTorch >= 2.1 and use_reentrant=False.')

        def context_fn() -> Tuple[Any, '_FunctionalQuantInterceptor']:
            """Return no-op forward and functional recompute contexts."""
            return contextlib.nullcontext(), _FunctionalQuantInterceptor(self)

        return context_fn


class _FunctionalQuantInterceptor(TorchFunctionMode):

    def __init__(self, parent: functional_quantization_mode) -> None:
        """Reuse a parent application's prepared state during recomputation."""
        super().__init__()
        self.parent = parent

    def __torch_function__(
            self, func: Callable, types: Tuple[Type, ...], args=(), kwargs=None) -> Any:
        """Delegate recompute interception to the active parent mode."""
        return functional_quantization_mode.__torch_function__(
            self.parent, func, types, args, kwargs)


def prepare_functional_quantization(
        model: nn.Module,
        quant_map: Dict[Callable, QuantSpecType],
        example_inputs: Optional[Tuple[Any, ...]] = None,
        example_kwargs: Optional[Dict[str, Any]] = None) -> FunctionalQuantState:
    """Discover functional call sites and instantiate their quantizers."""
    if example_inputs is None and example_kwargs is None:
        raise ValueError(
            'prepare_functional_quantization requires example_inputs and/or example_kwargs.')
    state = FunctionalQuantState(model, quant_map)
    return _FunctionalQuantBuilder(state).build(example_inputs, example_kwargs)


def remove_functional_quantization(model: nn.Module) -> None:
    """Remove functional quantization from *model* when its state is unavailable."""
    state = getattr(model, _STATE_NAME, None)
    if isinstance(state, FunctionalQuantState):
        state.cleanup()
        return
    if hasattr(model, _CONTAINER_NAME):
        delattr(model, _CONTAINER_NAME)
    for module in model.modules():
        for name in list(getattr(module, 'parametrizations', {}).keys()):
            _remove_functional_parametrization(module, name)
