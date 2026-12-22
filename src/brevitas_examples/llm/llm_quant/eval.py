# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Adapted from https://github.com/huggingface/optimum-amd, released under the following LICENSE:

MIT License

Copyright (c) 2023 Hugging Face

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import random
from typing import Any
from typing import Dict
from typing import Iterable
from typing import Iterator
from typing import List
from typing import NamedTuple
from typing import Optional
from typing import Tuple

import numpy as np
import torch
from tqdm import tqdm

from brevitas_examples.llm.llm_quant.data_utils import recursive_to_device
from brevitas_examples.llm.llm_quant.metrics import EAR
from brevitas_examples.llm.llm_quant.metrics import KLD
from brevitas_examples.llm.llm_quant.metrics import Perplexity


def create_validation_dataloader(data, seqlen, device):
    nsamples = data['input_ids'].numel() // seqlen
    val_dataloader = []
    for i in tqdm(range(nsamples)):
        batch = data['input_ids'][:, (i * seqlen):((i + 1) * seqlen)].to(device)
        attention_mask = torch.ones_like(batch)
        val_dataloader.append({'input_ids': batch, 'attention_mask': attention_mask})
    return val_dataloader


class ProbabilityChunk(NamedTuple):
    """Store probabilities for one evaluation chunk."""

    token_ids: torch.Tensor
    probabilities: torch.Tensor


class EvaluationResults(NamedTuple):
    """Store metrics, their standard errors, and probabilities."""

    ppl: Optional[float] = None
    ppl_std: Optional[float] = None
    ear: Optional[float] = None
    ear_std: Optional[float] = None
    kld: Optional[float] = None
    kld_std: Optional[float] = None
    probabilities: Optional[List[ProbabilityChunk]] = None


def _set_eval_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)


def _move_input_to_model_device(model: torch.nn.Module, sample: Dict[str, Any]) -> Dict[str, Any]:
    use_accelerate = hasattr(model, "hf_device_map")
    if not use_accelerate or not hasattr(model, "_hf_hook"):
        device = next(model.parameters()).device
    else:
        device = model._hf_hook.execution_device
    return recursive_to_device(sample, device)


def _get_shifted_logits_and_labels(
        model: torch.nn.Module,
        data: Iterable[Dict],
        context_length: int,
        tokenizer: Any,
        seed: int = 0,
        dtype: torch.dtype = torch.float32) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield shifted logits and labels for next-token evaluation."""

    _set_eval_seed(seed)
    model = model.eval()
    for sample in tqdm(data, desc="Computing..."):
        sample_length = sample["input_ids"].shape[1]
        for start_index in range(0, sample_length, context_length * 2):
            end_index = min(start_index + sample_length, sample_length - 1)
            subsample = {key: value[:, start_index:end_index + 1] for (key, value) in sample.items()}

            # FX models require the traced cache input.
            if "past_key_values" in sample and isinstance(model, torch.fx.GraphModule):
                subsample["past_key_values"] = sample["past_key_values"]

            subsample = _move_input_to_model_device(model, subsample)
            logits = model(**subsample)["logits"]
            yield logits[:, context_length - 1:-1].to(dtype), \
                subsample["input_ids"][:, context_length:]


@torch.no_grad()
def compute_float_evaluation_metrics(
        model: torch.nn.Module,
        data: Iterable[Dict],
        context_length: int,
        tokenizer: Any,
        top_k: int = 10,
        seed: int = 0,
        dtype: torch.dtype = torch.float32) -> EvaluationResults:
    """Compute float PPL and cache top-K probabilities."""

    assert top_k > 0, "top_k must be positive."

    ppl = Perplexity(dtype=dtype, seed=seed)
    chunks = []
    for logits, labels in _get_shifted_logits_and_labels(
            model, data, context_length, tokenizer, seed=seed, dtype=dtype):
        if top_k > logits.shape[-1]:
            raise ValueError(f"top_k ({top_k}) exceeds the vocabulary size ({logits.shape[-1]}).")
        ppl.update(logits, labels)
        top_logits, top_ids = logits.topk(top_k, dim=-1)
        top_probabilities = torch.exp(top_logits - logits.logsumexp(dim=-1, keepdim=True))
        chunks.append(
            ProbabilityChunk(
                token_ids=top_ids.to(device="cpu", dtype=torch.int32),
                probabilities=top_probabilities.to(device="cpu", dtype=torch.float32)))

    ppl_value, ppl_standard_error = ppl.finalize()
    return EvaluationResults(ppl=ppl_value, ppl_std=ppl_standard_error, probabilities=chunks)


@torch.no_grad()
def compute_quantized_evaluation_metrics(
        model: torch.nn.Module,
        data: Iterable[Dict],
        context_length: int,
        tokenizer: Any,
        reference_probabilities: List[ProbabilityChunk],
        normalize: bool = True,
        seed: int = 0,
        dtype: torch.dtype = torch.float32) -> EvaluationResults:
    """Compute quantized PPL, EAR, and top-K KLD.

    By default, normalize both distributions by the reference top-K probability mass.
    A quantized model that matches the reference top-K probabilities then gets
    an EAR of 1.0. Set normalize to False to use unnormalized EAR and KLD.
    """

    ppl = Perplexity(dtype=dtype, seed=seed)
    ear = EAR(normalize=normalize, dtype=dtype, seed=seed)
    kld = KLD(normalize=normalize, dtype=dtype, seed=seed)
    assert len(data) == len(reference_probabilities), \
        "Evaluation data and reference probabilities must have the same length."
    logits_and_labels = _get_shifted_logits_and_labels(
        model, data, context_length, tokenizer, seed=seed, dtype=dtype)
    for (logits, labels), reference_chunk in zip(logits_and_labels, reference_probabilities):
        ppl.update(logits, labels)

        # Token IDs are stored as int32 in the cache. We convert them to int64 here because
        # gather expects int64 indices.
        token_ids = reference_chunk.token_ids.to(device=logits.device, dtype=torch.int64)
        reference_p = reference_chunk.probabilities.to(device=logits.device)
        quantized_q = torch.softmax(logits.to(dtype=torch.float32), dim=-1).gather(-1, token_ids)
        ear.update(quantized_q, reference_p)
        kld.update(quantized_q, reference_p)

    ppl_value, ppl_standard_error = ppl.finalize()
    ear_value, ear_standard_error = ear.finalize()
    kld_value, kld_standard_error = kld.finalize()
    return EvaluationResults(
        ppl=ppl_value,
        ppl_std=ppl_standard_error,
        ear=ear_value,
        ear_std=ear_standard_error,
        kld=kld_value,
        kld_std=kld_standard_error)
