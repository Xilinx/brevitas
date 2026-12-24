# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch
from torch import Tensor

try:
    from torch.linalg import LinAlgError
except:
    LinAlgError = RuntimeError

import warnings

from brevitas.graph.gpfq import GPFQ
from brevitas.graph.gpfq import gpfq_mode
from brevitas.graph.gpxq import GPxQ
from brevitas.graph.gpxq import is_supported_gpxq_op
from brevitas.graph.gpxq import is_weight_quant_enabled
from brevitas.graph.gpxq import SUPPORTED_CONV_OP
from brevitas.graph.utils import is_conv_transposed
from brevitas.graph.utils import is_quant_module
from brevitas.graph.utils import power_iteration
from brevitas.utils.torch_utils import StopFwdException


class Qronos(GPFQ):
    """
    Implementation of Qronos as proposed in: https://openreview.net/pdf?id=7axclBCYul

    The layer update follows Remark 5.2 in `Provable Post-Training Quantization:
    Theoretical Analysis of OPTQ and Qronos` (https://arxiv.org/abs/2508.04853).
    """

    @staticmethod
    def is_projection_target(layer):
        """Return whether a supported layer should skip Qronos weight rounding."""
        return is_supported_gpxq_op(layer) and not is_weight_quant_enabled(layer)

    def __init__(
            self,
            layer,
            name,
            act_order,
            len_parallel_layers,
            create_weight_orig,
            num_blocks: int = 100,
            alpha: float = 1e-6,
            device: str = 'cpu',
            dtype: torch.dtype = torch.float32) -> None:
        # Weight quantizers can be disabled temporarily during reference replay.
        self.projection_only = self.is_projection_target(layer)
        if self.projection_only:
            if is_quant_module(layer) and hasattr(layer, 'weight_orig'):
                raise ValueError(f'Float Qronos target {name!r} uses a separate original weight.')
            create_weight_orig = False
        super().__init__(
            layer, name, act_order, len_parallel_layers, create_weight_orig, device, dtype)

        # Mixins may override _resolve_blocksize (e.g. PiSO aligns blocks with groups).
        self.blocksize = self._resolve_blocksize(num_blocks)

        self.alpha = alpha

    def update_batch(self, module, input, current_layer):
        if self.disable_pre_forward_hook:
            return input

        # Update reference to current layer
        current_layer.layer_names.add(self.name)
        # NOTE: batch_size = seqlen for language models here
        inp_processed = self.process_input(input)  # [groups, in_features, batch_size]
        inp_processed = inp_processed.to(self.dtype)
        batch_size = inp_processed.shape[-1]

        # The runner always collects the quantized input before its float pair.
        # Without a weight quantizer, the pending input identifies the second pass.
        quant_pass = (
            self.quant_input is None if self.projection_only else is_weight_quant_enabled(module))
        if not quant_pass:
            self.G *= (self.nsamples - batch_size) / self.nsamples
            inp_processed = inp_processed / math.sqrt(self.nsamples)
            if self.use_intermediate_buffer:
                self.B.copy_(inp_processed.bmm(self.quant_input.transpose(2, 1)))
                self.G += self.B
            else:
                self.G += inp_processed.bmm(self.quant_input.transpose(2, 1))
            self.quant_input = None
        else:
            self.nsamples += batch_size
            self.H *= (self.nsamples - batch_size) / self.nsamples
            inp_processed = inp_processed / math.sqrt(self.nsamples)
            if self.use_intermediate_buffer:
                self.B.copy_(inp_processed.bmm(inp_processed.transpose(2, 1)))
                self.H += self.B
            else:
                self.H += inp_processed.bmm(inp_processed.transpose(2, 1))
            assert self.quant_input is None
            self.quant_input = inp_processed

        # If we are executing Qronos with group_of_parallel_layers, we keep track of how many forward
        # we executed. Once we executed as many as the number of parallel_layers, we raise
        # StopFwdException
        current_layer.forward_count += 1
        if current_layer.forward_count == self.len_parallel_layers:
            current_layer.forward_count = 0
            raise StopFwdException

    @GPxQ.materialize_layer_params
    def single_layer_update(self, beta: int = 1e4):
        if not self.projection_only:
            assert not self.layer.weight_quant.requires_quant_input, \
                "Error: Qronos does not support weight quantizers that require metadata from input quantizers."
            assert hasattr(self.layer, 'weight_orig'), \
                "Error: Qronos requires the original weights to be stored, see `create_weight_orig`."
        if self.use_intermediate_buffer:
            del self.B  # free memory

        layer_weight: Tensor = self.layer.weight.data
        weight = layer_weight
        # The current target has not been updated yet in projection-only mode.
        weight_orig: Tensor = weight if self.projection_only else self.layer.weight_orig.data
        dev = weight.device
        weight_orig = weight_orig.to(dev)

        # Store the original dtype of the weights
        # During computation, everything is converted to float32.
        # When the weights are updated, we cast everything back to the original dtype
        dtype = weight.dtype

        if isinstance(self.layer, SUPPORTED_CONV_OP):
            if is_conv_transposed(self.layer):
                weight = weight.transpose(1, 0)  # This performs a view
                weight_orig = weight_orig.transpose(1, 0)
            weight = weight.flatten(1)
            if not self.projection_only:
                weight_orig = weight_orig.flatten(1)
        weight = weight.view(self.groups, -1, weight.shape[-1])  # [Groups, OC/Groups, IC]
        weight_orig = weight if self.projection_only else weight_orig.view(
            self.groups, -1, weight_orig.shape[-1])  # [Groups, OC/Groups, IC]

        assert not torch.isnan(self.H).any(), f"Error in {self.name}"
        assert not torch.isnan(self.G).any(), f"Error in {self.name}"

        # Compute the regularized inverse once.
        self.iH = self.H.clone()
        diag = torch.arange(self.columns, device=self.device)
        damp = torch.zeros(self.groups, device=self.device, dtype=self.dtype)

        # Try to compute the inverse of the regularized Hessian.
        try:
            for group_index in range(self.groups):
                # Estimate the maximum eigenvalue with power iteration.
                damp[group_index] = self.alpha * power_iteration(self.H[group_index], 30)
                self.iH[group_index, diag, diag] += damp[group_index]
                self.iH[group_index] = torch.linalg.cholesky(self.iH[group_index])
                self.iH[group_index] = torch.cholesky_inverse(self.iH[group_index])
                self.G[group_index, diag, diag] += damp[group_index]
        except LinAlgError:
            warnings.warn(
                f'Failed to compute the inverse of H for layer {self.name}. '
                f'Qronos will not be applied. '
                f'Increasing the number of samples might fix this issue.')
            self._on_layer_finished()
            return

        self.iH = self.iH.to(dev)
        self.G = self.G.to(dev)

        # Apply the regularized least-squares projection from Remark 5.2.
        for group_index in range(self.groups):
            weight[group_index].copy_((
                weight_orig[group_index].to(self.dtype).matmul(self.G[group_index]).matmul(
                    self.iH[group_index])).to(dtype))

        if self.projection_only:
            # Flattening a channels-last kernel can materialize a contiguous copy.
            if weight.data_ptr() != layer_weight.data_ptr():
                layer_weight.copy_(weight.view_as(layer_weight))
            self._on_layer_finished()
            return

        # List the permutations for the inverse Hessian and weight matrix.
        # Keep one permutation for each convolution group.
        permutation_list = []
        for group_index in range(self.groups):
            if self.act_order:
                # Quantize weights with larger activation magnitudes first.
                # Mixins can override the ordering (for example, group-aware ordering).
                perm = self._act_order_permutation(self.H[group_index])
            else:
                # Keep the original order.
                perm = torch.arange(self.columns, device=dev)
            permutation_list.append(perm.to(dev))
            self.iH[group_index] = self.iH[group_index, perm, :][:, perm]

        # Hook before error correction. PiSO optimizes the layer scale here.
        # Error correction starts after the least-squares projection.
        # H and G keep the natural column order at this point. PiSO supports one group only.
        self._on_error_correction_starts(permutation_list[0])

        del self.G, self.H  # memory management

        # Compute the upper Cholesky factor used by GPTQ error diffusion.
        try:
            for group_index in range(self.groups):
                # Scale the inverse before factorization for numerical stability.
                self.iH[group_index] = torch.linalg.cholesky(
                    self.iH[group_index] * beta, upper=True) / math.sqrt(beta)
        except LinAlgError:
            warnings.warn(
                f'Failed to compute Cholesky decomposition for layer {self.name}. '
                f'Qronos will not be applied. '
                f'Increasing the number of samples might fix this issue.')
            self._on_layer_finished()
            return

        for i1 in range(0, self.columns, self.blocksize):
            i2 = min(i1 + self.blocksize, self.columns)
            count = i2 - i1
            error_block = torch.zeros_like(
                weight[:, :, :count], dtype=self.dtype)  # [groups, OC/groups, i2-i1]
            h_inv_block = self.iH[:, i1:i2, i1:i2]

            # Correct the quantization error within the block.
            for i in range(count):
                # Let a PiSO mixin optimize a group's scale when column i1+i starts
                # a new group, before its weights are quantized. No-op otherwise.
                self._on_column_reached(i1 + i)

                q_groups = self.get_quant_weights(i, i1, permutation_list)  # [groups, OC/groups]
                for group_index in range(self.groups):
                    perm = permutation_list[group_index]
                    q = q_groups[group_index].to(self.dtype)  # [OC/groups]
                    w = weight[group_index, :, perm[i1 + i]].to(self.dtype)  # [OC/groups]
                    d = h_inv_block[group_index, i, i]  # [1]
                    error = (w - q) / d  # [OC/groups]
                    error_block[group_index, :, i] = error
                    # Update the remaining weights in the block.
                    weight[group_index, :, perm[i1 + i:i2]] -= (
                        error.unsqueeze(1).matmul(h_inv_block[group_index, i,
                                                              i:].unsqueeze(0))).to(dtype)

            # Correct the quantization error outside the block.
            for group_index in range(self.groups):
                perm = permutation_list[group_index]
                weight[group_index, :, perm[i2:]] -= (
                    error_block[group_index].matmul(self.iH[group_index, i1:i2, i2:])).to(dtype)
        del self.iH  # memory management

        self._on_layer_finished()


class qronos_mode(gpfq_mode):
    """Apply Qronos to supported layers with or without weight quantization."""

    def __init__(self, model, *, algorithm_impl=Qronos, **kwargs):
        super().__init__(model, algorithm_impl=algorithm_impl, **kwargs)

    def _is_module_supported(self, module):
        return Qronos.is_projection_target(module) or super()._is_module_supported(module)
