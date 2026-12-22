# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from abc import ABC
from abc import abstractmethod
from typing import Callable
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
from scipy.stats import bootstrap
import torch
from torch import nn


def _bootstrap_standard_error(
        values: torch.Tensor,
        statistic: Callable,
        seed: int,
        batch_size: int = 128,
        n_resamples: int = 1000) -> Optional[float]:
    assert isinstance(values, torch.Tensor), "values must be a torch.Tensor."
    assert values.ndim == 1, "values must be one-dimensional."
    assert batch_size > 0, "batch_size must be positive."
    assert n_resamples > 0, "n_resamples must be positive."
    values = values.detach().cpu().numpy()
    # Two observations are necessary to define a standard error.
    if values.size < 2:
        return None
    # Constant observations define a bootstrap standard error of zero.
    if np.all(values == values[0]):
        return 0.0
    result = bootstrap(
        data=(values,),
        statistic=statistic,
        n_resamples=n_resamples,
        batch=min(batch_size, values.size),
        vectorized=True,
        confidence_level=0.95,
        method="BCa",
        random_state=seed)
    return float(result.standard_error)


class MetricBase(ABC):

    def __init__(self, dtype: torch.dtype = torch.float32, seed: int = 0):
        self.dtype = dtype
        self.seed = seed

    @abstractmethod
    def update(self, output: torch.Tensor, target: torch.Tensor) -> None:
        """Update the metric state with one evaluation chunk."""
        raise NotImplementedError

    @abstractmethod
    def finalize(self) -> Tuple[float, Optional[float]]:
        """Return the metric value and its bootstrap standard error."""
        raise NotImplementedError


class Perplexity(MetricBase):

    def __init__(self, dtype: torch.dtype = torch.float32, seed: int = 0):
        super().__init__(dtype=dtype, seed=seed)
        self.nlls: List[torch.Tensor] = []

    def update(self, output: torch.Tensor, target: torch.Tensor) -> None:
        nll = nn.functional.cross_entropy(
            output.reshape(-1, output.shape[-1]), target.reshape(-1), reduction="none")
        self.nlls.append(nll.detach().to(device="cpu", dtype=self.dtype))

    def finalize(self) -> Tuple[float, Optional[float]]:
        nlls = torch.cat(self.nlls).flatten()
        value = torch.exp(nlls.mean()).item()
        standard_error = _bootstrap_standard_error(
            nlls, lambda values, axis: np.exp(np.mean(values, axis=axis)), self.seed)
        return value, standard_error


class EAR(MetricBase):
    """
    Expected Acceptance Rate (EAR) as proposed in https://arxiv.org/pdf/2605.02404
    """

    def __init__(self, normalize: bool = True, dtype: torch.dtype = torch.float32, seed: int = 0):
        super().__init__(dtype=dtype, seed=seed)
        self.ears: List[torch.Tensor] = []
        # Normalize by the reference top-K probability mass when requested
        self.normalize = normalize

    def update(self, output: torch.Tensor, target: torch.Tensor) -> None:
        output = output.to(dtype=self.dtype)
        target = target.to(dtype=self.dtype)
        if self.normalize:
            reference_mass = target.sum(dim=-1, keepdim=True)
            output = output / reference_mass
            target = target / reference_mass
        # Reduce the top-K dimension to one EAR value for each predicted token.
        values = torch.minimum(output, target).sum(dim=-1)
        self.ears.append(values.detach().to(device="cpu", dtype=self.dtype))

    def finalize(self) -> Tuple[float, Optional[float]]:
        ears = torch.cat(self.ears).flatten()
        value = ears.mean().item()
        standard_error = _bootstrap_standard_error(ears, np.mean, self.seed)
        return value, standard_error


class KLD(MetricBase):

    def __init__(self, normalize: bool = True, dtype: torch.dtype = torch.float32, seed: int = 0):
        super().__init__(dtype=dtype, seed=seed)
        self.klds: List[torch.Tensor] = []
        # Normalize by the reference top-K probability mass when requested
        self.normalize = normalize

    def update(self, output: torch.Tensor, target: torch.Tensor) -> None:
        output = output.to(dtype=self.dtype)
        target = target.to(dtype=self.dtype)
        if self.normalize:
            reference_mass = target.sum(dim=-1, keepdim=True)
            output = output / reference_mass
            target = target / reference_mass
        # Reduce the top-K dimension to one KLD value for each predicted token.
        values = (target * (target.log() - output.log())).sum(dim=-1)
        self.klds.append(values.detach().to(device="cpu", dtype=self.dtype))

    def finalize(self) -> Tuple[float, Optional[float]]:
        klds = torch.cat(self.klds).flatten()
        value = klds.mean().item()
        standard_error = _bootstrap_standard_error(klds, np.mean, self.seed)
        return value, standard_error
