# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Single source of truth for how evaluation metrics are written to, and read
back from, a job log.

The entrypoint reports metrics with :meth:`LogMetric.report`, and the benchmark
recovers them from a crashed job's log with :meth:`LogMetric.parse`. Keeping
both sides here means a label can never drift out of sync with the pattern that
reads it.

This module is intentionally free of heavy imports: the benchmark entry points
import it without pulling in torch.
"""

import re
from typing import Iterable
from typing import List
from typing import NamedTuple
from typing import Optional
from typing import Tuple


class LogMetric(NamedTuple):
    """A metric reported for the train and test splits."""

    name: str
    label: str
    precision: int = 3
    reports_top_k: bool = False

    @property
    def std_name(self) -> str:
        return f"{self.name}_std"

    def result_name(self, split: str) -> str:
        return f"{self.name}_{split}"

    def std_result_name(self, split: str) -> str:
        return f"{self.std_name}_{split}"

    def format(self, value: float, standard_error: Optional[float]) -> str:
        # Reported as "<value> +/- <standard error>". ASCII is used on purpose,
        # since the logs are also read back on Windows consoles.
        if standard_error is None:
            return f"{value:.{self.precision}f}"
        return f"{value:.{self.precision}f} +/- {standard_error:.{self.precision}f}"

    def report(
            self,
            dataset: str,
            train_value: float,
            train_standard_error: Optional[float],
            test_value: float,
            test_standard_error: Optional[float],
            top_k: Optional[int] = None) -> str:
        label = self.label
        if self.reports_top_k:
            if top_k is None:
                raise ValueError("top_k is required for this metric.")
            label = f"{label} @ top-{top_k}"
        return (
            f"{label} ({dataset}): "
            f"train={self.format(train_value, train_standard_error)}, "
            f"test={self.format(test_value, test_standard_error)}")

    def parse(
            self, job_log: str
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        # Keep each standard error optional to parse logs from older runs.
        label_pattern = re.escape(self.label)
        if self.reports_top_k:
            label_pattern += r" @ top-\d+"
        match = re.search(
            rf"{label_pattern} \((.*?)\): "
            rf"train[:=]\s*(-?\d+\.\d+)(?:\s*\+/-\s*(\d+\.\d+))?, "
            rf"test[:=]\s*(-?\d+\.\d+)(?:\s*\+/-\s*(\d+\.\d+))?",
            job_log)
        if match is None:
            return None, None, None, None
        train_standard_error = float(match.group(3)) if match.group(3) is not None else None
        test_standard_error = float(match.group(5)) if match.group(5) is not None else None
        return float(match.group(2)), train_standard_error, float(
            match.group(4)), test_standard_error


FLOAT_PPL = LogMetric("float_ppl", "Float perplexity")
QUANT_PPL = LogMetric("quant_ppl", "Quantized perplexity")
QUANT_EAR = LogMetric(
    "quant_ear", "Quantized expected acceptance rate", precision=6, reports_top_k=True)
QUANT_KLD = LogMetric(
    "quant_kld", "Quantized KL divergence", precision=6, reports_top_k=True)

LLM_LOG_METRICS: Tuple[LogMetric, ...] = (FLOAT_PPL, QUANT_PPL, QUANT_EAR, QUANT_KLD)


def result_keys(metrics: Iterable[LogMetric]) -> List[str]:
    """Return the result dictionary keys contributed by ``metrics``, in order."""
    return [
        key
        for split in ("train", "test")
        for metric in metrics
        for key in (metric.result_name(split), metric.std_result_name(split))]
