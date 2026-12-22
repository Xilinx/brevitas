# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from argparse import ArgumentParser
from argparse import Namespace
import re
import sys
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from brevitas_examples.common.benchmark.utils import BenchmarkUtils
from brevitas_examples.common.benchmark.utils import EntryPointUtils
from brevitas_examples.common.benchmark.utils import GridSearchUtils
from brevitas_examples.llm.llm_args import create_args_parser as create_llm_args_parser
from brevitas_examples.llm.llm_args import validate as validate_llm_args


def _parse_metric_line(
    job_log: str, label_pattern: str
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    match = re.search(
        rf"{label_pattern} \((.*?)\): "
        rf"train[:=]\s*(-?\d+\.\d+)(?:\s*±\s*(\d+\.\d+))?, "
        rf"test[:=]\s*(-?\d+\.\d+)(?:\s*±\s*(\d+\.\d+))?",
        job_log)
    if match is None:
        return None, None, None, None
    train_standard_error = float(match.group(3)) if match.group(3) is not None else None
    test_standard_error = float(match.group(5)) if match.group(5) is not None else None
    return float(match.group(2)), train_standard_error, float(match.group(4)), test_standard_error


class LLMEntryPointUtils(EntryPointUtils):

    argument_parser: ArgumentParser = create_llm_args_parser()
    eval_metrics: List[str] = [
        "float_ppl_train",
        "float_ppl_std_train",
        "quant_ppl_train",
        "quant_ppl_std_train",
        "quant_ear_train",
        "quant_ear_std_train",
        "quant_kld_train",
        "quant_kld_std_train",
        "float_ppl_test",
        "float_ppl_std_test",
        "quant_ppl_test",
        "quant_ppl_std_test",
        "quant_ear_test",
        "quant_ear_std_test",
        "quant_kld_test",
        "quant_kld_std_test"]

    @staticmethod
    def parse_log(job_log: str) -> Dict[str, Any]:
        float_ppl = _parse_metric_line(job_log, r"Float perplexity")
        quant_ppl = _parse_metric_line(job_log, r"Quantized perplexity")
        quant_ear = _parse_metric_line(job_log, r"Quantized expected acceptance rate @ top-\d+")
        quant_kld = _parse_metric_line(job_log, r"Quantized KL divergence @ top-\d+")
        # Search for dictionary in log
        few_shot_eval_line = re.findall(r"({.*?})", job_log)
        # Retrieve last dictionary, in case other dictionaries were printed to the log
        few_shot_eval = eval(few_shot_eval_line[-1]) if len(few_shot_eval_line) > 0 else {}
        # Return the results from the log as a dictionary
        job_log_results = {
            "float_ppl_train": float_ppl[0],
            "float_ppl_std_train": float_ppl[1],
            "quant_ppl_train": quant_ppl[0],
            "quant_ppl_std_train": quant_ppl[1],
            "quant_ear_train": quant_ear[0],
            "quant_ear_std_train": quant_ear[1],
            "quant_kld_train": quant_kld[0],
            "quant_kld_std_train": quant_kld[1],
            "float_ppl_test": float_ppl[2],
            "float_ppl_std_test": float_ppl[3],
            "quant_ppl_test": quant_ppl[2],
            "quant_ppl_std_test": quant_ppl[3],
            "quant_ear_test": quant_ear[2],
            "quant_ear_std_test": quant_ear[3],
            "quant_kld_test": quant_kld[2],
            "quant_kld_std_test": quant_kld[3],
            **few_shot_eval}
        return job_log_results

    @staticmethod
    def validate(args: Namespace, extra_args: Optional[List[str]] = None) -> None:
        validate_llm_args(args=args, extra_args=extra_args)

    @staticmethod
    def entrypoint_main(
            args: Namespace,
            extra_args: Optional[List[str]] = None,
            job_folder: Optional[str] = None) -> Tuple[Dict, Any]:
        from brevitas_examples.llm.main import quantize_llm
        return quantize_llm(args=args, extra_args=extra_args)


class LLMGridBenchmark(BenchmarkUtils):
    entry_point_utils = LLMEntryPointUtils
    search_utils = GridSearchUtils


if __name__ == "__main__":
    LLMGridBenchmark.run(sys.argv[1:])
