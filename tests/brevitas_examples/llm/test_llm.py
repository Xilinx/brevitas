# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from argparse import ArgumentParser
from argparse import Namespace
import logging
import os
import platform
import shutil
import tempfile
from types import SimpleNamespace
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from unittest.mock import patch
import warnings

from accelerate.hooks import add_hook_to_module
from accelerate.hooks import AlignDevicesHook
from datasets import Dataset
import onnx
from packaging import version
import pytest
import pytest_cases
import torch
from torch import nn
import torch.nn.utils.parametrize as parametrize
import transformers

from brevitas import config
from brevitas import torch_version
from brevitas.graph.equalize import _compute_rotations
from brevitas.graph.equalize import Region
from brevitas.utils.parametrization_utils import extract_trainable_rotation_matrices
from brevitas.utils.parametrization_utils import RotationWeightParametrization
from brevitas.utils.python_utils import Registry
from brevitas_examples.common.accelerate_utils.accelerate import remove_hooks
from brevitas_examples.common.generative.quantizers import BaseQuantizer
from brevitas_examples.common.generative.quantizers import QUANTIZERS_REGISTRY
from brevitas_examples.llm.llm_args import create_args_parser
from brevitas_examples.llm.llm_args import dynamo_required
from brevitas_examples.llm.llm_quant import rotation_optimization
from brevitas_examples.llm.llm_quant.ln_affine_merge import rmsnorm_patch
from brevitas_examples.llm.llm_quant.parse_utils import parse_custom_trainer
from brevitas_examples.llm.llm_quant.rotation_optimization import _resolve_trainer_cls
from brevitas_examples.llm.llm_quant.rotation_optimization import apply_fine_tuning
from brevitas_examples.llm.llm_quant.rotation_optimization import parse_rotation_optimization_args
from brevitas_examples.llm.llm_quant.rotation_optimization import RotationTrainer
from brevitas_examples.llm.llm_quant.run_utils import fix_rewriter
from brevitas_examples.llm.llm_quant.trainer_utils import _build_optimizers_from_configs
from brevitas_examples.llm.llm_quant.trainer_utils import GeneralizedTrainer
from brevitas_examples.llm.llm_quant.trainer_utils import TRAINER_REGISTRY
from brevitas_examples.llm.main import main as llm_main
from brevitas_examples.llm.main import quantize_llm
from tests.brevitas_examples.common import assert_layer_types
from tests.brevitas_examples.common import assert_layer_types_count
from tests.brevitas_examples.common import assert_metrics
from tests.brevitas_examples.common import get_default_args
from tests.brevitas_examples.common import parse_args_and_defaults
from tests.brevitas_examples.common import process_args_and_metrics
from tests.brevitas_examples.common import UpdatableNamespace
from tests.brevitas_examples.llm.test_cases import LLMPerplexityCases
from tests.brevitas_examples.llm.test_cases import LLMQuantLayerCountCases
from tests.brevitas_examples.llm.test_cases import LLMQuantLayerTypeCases
from tests.brevitas_examples.llm.test_cases import LLMRotationOptimizationCases
from tests.brevitas_examples.llm.test_cases import LLMRunCases
from tests.conftest import SEED
from tests.marker import jit_disabled_for_dynamic_quant_act
from tests.marker import jit_disabled_for_export

ATOL_PPL = 1e+01
RTOL_PPL = 1e-04

ATOL_ACC = 5e-1
RTOL_ACC = 1e-5


def mock_load_raw_dataset(dataset_name: str, split: str, seed: int = 42) -> Dataset:
    assert dataset_name == "c4", f"Expected dataset_name to be c4 but got {dataset_name} instead"
    assert split in ["train", "validation"], f"Expected split to be 'train' or 'validation' but got "
    # Contains information from allenai/c4 (https://huggingface.co/datasets/allenai/c4) which is made available under the ODC Attribution License.
    C4_TEXTS = [
        "Luxembourg's professional networking group for women will host a discussion about promoting Luxembourg abroad.\n(JB) Luxembourg's female only professional networking group will host a discussion about promoting Luxembourg abroad.\nSpeaker Carole Tompers, who is responsible for promoting the Made in Luxembourg products and services to foreign markets, will take guests on a whistle stop tour of the country's key assets.\nHer speech will explore the Nations Brand Index 2010, delve into what makes a Luxembourg brand and suggest ways of strengthening and promoting existing brands abroad.\nMs Tompers has a strong track record in marketing and communications. She currently serves as Secretary General at Luxembourg for Business.\nShe has previously worked on promotional projects with various ministries, the Chamber of Commerce, the Office Ducroire, the National Credit and Investment Corporation, the Chamber of Crafts and Luxembourg's Business Federation.\nThe event is organised by the Network at the Sofitel Kirchberg on November 16, from 7.30pm."
    ]
    return Dataset.from_dict({
        "text": C4_TEXTS,})


def mock_compute_rotations(
    model: nn.Module,
    regions: List[Region],
    full_rotation_method='had',
    fuse_rotations: bool = True,
    expansion_step: int = 1,
    rotation_block_size: Optional[int] = None,
    disable_block_rotation_for_fused: bool = False,
    generator: Optional[torch.Generator] = None,
):
    generator = torch.Generator()
    generator.manual_seed(SEED)

    return _compute_rotations(
        model=model,
        regions=regions,
        full_rotation_method=full_rotation_method,
        fuse_rotations=fuse_rotations,
        expansion_step=expansion_step,
        rotation_block_size=rotation_block_size,
        disable_block_rotation_for_fused=disable_block_rotation_for_fused,
        generator=generator)


def ptid2pathname(string):
    return string.replace("/", "-").replace(":", "-")


# Check that all args in args are used
def validate_args(parser: ArgumentParser, args: Namespace) -> None:
    a, da = parse_args_and_defaults(args, parser)
    for k in a.keys():
        assert k in da.keys(), f"Key {k} does not seem to be a valid argument for `quantize_llm`"
    if args.gpxq_block_name == "model.layers" and args.learned_round is not None and "opt" in args.model.lower(
    ):
        pytest.skip(
            f"OPT-style model {args.model} not support with learned_round={args.learned_round} with block module named {args.gpxq_block_name}"
        )

    use_dynamo = dynamo_required(args)
    #if use_dynamo and not model_with_ppl.supports_fx:
    #    pytest.xfail(f"{model_with_ppl.name} does not support FX")
    if args.input_scale_type == 'dynamic' and config.JIT_ENABLED:
        pytest.skip("Dynamic activation not compatible with JIT")
    if platform.system() == 'Windows' and use_dynamo:
        pytest.skip("Skipping dynamo + Windows")

    if args.weight_param_method == 'hqo' and config.JIT_ENABLED:
        pytest.skip("Local loss mode requires JIT to be disabled")


@pytest.fixture
def parser() -> ArgumentParser:
    return create_args_parser()


@pytest.fixture
def main(parser) -> Callable:

    def wrapper_main(
            args: UpdatableNamespace,
            extra_args: Optional[List[str]] = None) -> Tuple[torch.nn.Module, Dict[str, float]]:
        # LightEval uses model_name in its cache path, so keep it separate from
        # the absolute local snapshot used for loading.
        lighteval_model_name = args.model
        if os.path.isabs(lighteval_model_name) and os.path.isdir(lighteval_model_name):
            # Strip the directory so it cannot override LightEval's cache root.
            lighteval_model_name = os.path.basename(os.path.normpath(lighteval_model_name))
        with patch('brevitas_examples.llm.llm_quant.data_utils.load_raw_dataset',
                   mock_load_raw_dataset):
            # Validate the arguments before running the entrypoint
            validate_args(parser, args)

            # torch < 2.7 + transformers >= 5.0: Dynamo export is unsupported.
            # Assert the guard fires, then skip.
            use_dynamo = dynamo_required(args)
            tr_ver = version.parse(transformers.__version__)
            if use_dynamo and torch_version < version.parse("2.7") and tr_ver >= version.parse(
                    "5.0"):
                with pytest.raises(RuntimeError, match="FX-based quantization.*is not supported"):
                    quantize_llm(args, extra_args=extra_args)
                pytest.skip(
                    f"FX-based quantization not supported with "
                    f"torch {torch_version} and transformers "
                    f"{tr_ver}")

            lighteval_dir = None
            if args.few_shot_eval == 'lighteval':
                lighteval_dir = tempfile.mkdtemp(prefix='brevitas-lighteval-')
            try:
                if lighteval_dir is None:
                    results, model = quantize_llm(args, extra_args=extra_args)
                else:
                    from brevitas_examples.llm import eval_lighteval

                    run_lighteval = eval_lighteval.run_lighteval

                    def run_lighteval_isolated(*run_args, **run_kwargs):
                        # Keep the local snapshot for tokenizer loading, but use
                        # a non-absolute name for LightEval's cache path.
                        run_kwargs['model_name'] = lighteval_model_name
                        run_kwargs['tokenizer'] = args.model
                        run_kwargs['output_dir'] = os.path.join(lighteval_dir, 'results')
                        run_kwargs['cache_dir'] = os.path.join(lighteval_dir, 'cache')
                        return run_lighteval(*run_args, **run_kwargs)

                    with patch.object(eval_lighteval,
                                      'run_lighteval',
                                      side_effect=run_lighteval_isolated):
                        results, model = quantize_llm(args, extra_args=extra_args)
            finally:
                if lighteval_dir is not None:
                    shutil.rmtree(lighteval_dir, ignore_errors=True)
        # Return the results along with the model
        return results, model

    return wrapper_main


@pytest_cases.fixture()
def default_run_args(parser: ArgumentParser, request):
    args = get_default_args(parser)
    args.nsamples = 2
    args.seqlen = 2
    args.model = "hf-internal-testing/tiny-random-MistralForCausalLM"
    args.dataset = "c4"
    args.eval = True
    #args.checkpoint = ptid2pathname(request.node.nodeid) + ".pth" # Example filename which won't clash
    args.export_prefix = ptid2pathname(request.node.nodeid)
    args.weight_bit_width = 8
    args.weight_quant_granularity = "per_channel"  # "per_tensor", "per_channel", "per_group".
    args.input_bit_width = 8
    args.act_calibration = True
    args.dtype = "float32"
    return args


@pytest.mark.llm
@pytest_cases.parametrize_with_cases("args_and_metrics", cases=LLMRunCases)
def test_small_models_run_args(caplog, args_and_metrics, main):
    caplog.set_level(logging.INFO)
    args, extra_args, _ = args_and_metrics
    main(args, extra_args)


@pytest.mark.llm
@pytest_cases.parametrize_with_cases("args_and_metrics", cases=LLMPerplexityCases)
def test_small_models_ppl(caplog, args_and_metrics, main):
    caplog.set_level(logging.INFO)
    args, extra_args, exp_metrics = args_and_metrics
    results, _ = main(args, extra_args)
    assert_metrics(results, exp_metrics, atol=ATOL_PPL, rtol=RTOL_PPL, strict=False)
    assert 0.0 <= results["quant_ear_test"] <= 1.0
    assert results["quant_kld_test"] is not None


@pytest.mark.llm
def test_small_model_eval_computes_ppl_and_ear(default_run_args, main):
    results, _ = main(default_run_args)

    assert results["float_ppl_test"] is not None
    assert results["quant_ppl_test"] is not None
    assert 0.0 <= results["quant_ear_test"] <= 1.0


@pytest.mark.llm
@pytest_cases.parametrize_with_cases("args_and_layer_types", cases=LLMQuantLayerTypeCases)
def test_small_models_quant_layer(caplog, args_and_layer_types, main):
    caplog.set_level(logging.INFO)
    args, extra_args, exp_metrics = args_and_layer_types
    _, model = main(args, extra_args)
    assert_layer_types(model, exp_metrics["exp_layer_types"])


@pytest.mark.llm
@pytest_cases.parametrize_with_cases("args_and_layer_types_count", cases=LLMQuantLayerCountCases)
def test_small_models_quant_layer_types_count(caplog, args_and_layer_types_count, main):
    caplog.set_level(logging.INFO)
    args, extra_args, exp_metrics = args_and_layer_types_count
    _, model = main(args, extra_args)
    assert_layer_types_count(model, exp_metrics["exp_layer_types_count"])


@pytest.mark.llm
def test_custom_quantizer_post_process(caplog, default_run_args, main):
    caplog.set_level(logging.INFO)

    @Registry.register(QUANTIZERS_REGISTRY, "example_inline_model_adjuster")
    class ExampleInlineModelAdjuster(BaseQuantizer):

        @classmethod
        def post_process_quant_model(cls, model: nn.Module) -> nn.Module:
            model.example_inline_model_adjuster_applied = True
            return model

    args = default_run_args
    args.model = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    args.custom_quantizer = "example_inline_model_adjuster"

    _, model = main(args)

    assert getattr(model, "example_inline_model_adjuster_applied", False)


@pytest.mark.llm
def test_custom_quantizer_file_override_and_post_process(caplog, default_run_args, main):
    caplog.set_level(logging.INFO)

    args = default_run_args
    args.model = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    args.custom_quantizer = (
        "tests/brevitas_examples/llm/test_plugin.py:example_quant_and_model_adjuster")

    _, model = main(args)

    assert getattr(model, "example_quant_and_model_adjuster_applied", False)

    weight_proxies = []
    for module in model.modules():
        if hasattr(module, 'weight_quant') and module.weight_quant is not None:
            weight_proxies.append(module.weight_quant)

    for m in model.model.layers:
        # Check input_quant are tied
        assert id(m.self_attn.q_proj.input_quant) == id(m.self_attn.k_proj.input_quant) == id(
            m.self_attn.v_proj.input_quant)
        assert id(m.mlp.up_proj.input_quant) == id(m.mlp.gate_proj.input_quant)

        # Check weight_quant are tied
        assert id(m.self_attn.q_proj.weight_quant) == id(m.self_attn.k_proj.weight_quant) == id(
            m.self_attn.v_proj.weight_quant)
        assert id(m.mlp.up_proj.weight_quant) == id(m.mlp.gate_proj.weight_quant)

    assert weight_proxies
    assert any(
        hasattr(proxy, 'bit_width') and proxy.bit_width() is not None and
        proxy.bit_width().item() == 4 for proxy in weight_proxies)


# Plugin spec for the example ``two_group_optimizer_trainer`` shipped with the
# tests. Importing it (via parse_custom_trainer) registers the trainer into
# TRAINER_REGISTRY as a side-effect.
_LLM_PLUGIN_SPEC = "tests/brevitas_examples/llm/test_plugin.py:two_group_optimizer_trainer"


class _TwoGroupToyModel(nn.Module):
    """Minimal model exposing both a ``q_proj`` submodule and a non-``q_proj``
    submodule, so both parameter selectors of the two-group trainer return
    non-empty parameter lists."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4)  # matched by _select_q_proj_params
        self.other_proj = nn.Linear(4, 4)  # matched by _select_non_q_proj_params

    def forward(self, x):
        return self.other_proj(self.q_proj(x))


@pytest.mark.llm
class TestTwoGroupOptimizerTrainer:
    """Tests for the example ``two_group_optimizer_trainer`` custom trainer.

    It registers a ``GeneralizedTrainer`` subclass whose single optimizer
    (AdamW) handles two parameter groups: ``q_proj`` params at ``q_proj_lr``
    and everything else at ``non_q_proj_lr``.
    """

    @pytest.fixture(autouse=True)
    def _load_plugin(self):
        # No skip: if the plugin file is missing, parse_custom_trainer raises
        # FileNotFoundError and the test (correctly) fails.
        parse_custom_trainer(_LLM_PLUGIN_SPEC)

    def _trainer_cls(self):
        return TRAINER_REGISTRY.get("two_group_optimizer_trainer")

    def test_registered(self):
        assert "two_group_optimizer_trainer" in TRAINER_REGISTRY.get_registered_keys()
        trainer_cls = TRAINER_REGISTRY.get("two_group_optimizer_trainer")
        assert issubclass(trainer_cls, GeneralizedTrainer)

    def test_default_lr_values(self):
        args = parse_rotation_optimization_args(
            extra_args=["--max_steps", "1"], trainer_cls=self._trainer_cls())
        assert args.q_proj_lr == pytest.approx(1e-3)
        assert args.non_q_proj_lr == pytest.approx(1e-2)

        os_args = args.optimizer_scheduler_args
        # A single optimizer with two parameter groups.
        assert len(os_args) == 1
        param_setup = os_args[0]["param_setup"]
        assert len(param_setup) == 2
        assert param_setup[0]["optimizer_kwargs"]["lr"] == pytest.approx(1e-3)
        assert param_setup[1]["optimizer_kwargs"]["lr"] == pytest.approx(1e-2)

    def test_cli_override_lr_values(self):
        extra = [
            "--max_steps",
            "1",
            "--q-proj-lr",
            "5e-4",
            "--non-q-proj-lr",
            "5e-2",]
        args = parse_rotation_optimization_args(extra_args=extra, trainer_cls=self._trainer_cls())
        assert args.q_proj_lr == pytest.approx(5e-4)
        assert args.non_q_proj_lr == pytest.approx(5e-2)

        param_setup = args.optimizer_scheduler_args[0]["param_setup"]
        assert param_setup[0]["optimizer_kwargs"]["lr"] == pytest.approx(5e-4)
        assert param_setup[1]["optimizer_kwargs"]["lr"] == pytest.approx(5e-2)

    def test_builds_single_optimizer_two_groups(self):
        args = parse_rotation_optimization_args(
            extra_args=["--max_steps", "1"], trainer_cls=self._trainer_cls())

        model = _TwoGroupToyModel()
        optimizer, _ = _build_optimizers_from_configs(model, args)

        # A single AdamW optimizer (not a MultiOptimizer) with two param groups.
        assert isinstance(optimizer, torch.optim.AdamW)
        assert len(optimizer.param_groups) == 2
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
        assert optimizer.param_groups[1]["lr"] == pytest.approx(1e-2)

        q_ids = {id(p) for name, p in model.named_parameters() if "q_proj" in name}
        group0_params = optimizer.param_groups[0]["params"]
        group1_params = optimizer.param_groups[1]["params"]
        # Each Linear contributes weight + bias.
        assert len(group0_params) == 2
        assert len(group1_params) == 2
        assert all(id(p) in q_ids for p in group0_params)
        assert all(id(p) not in q_ids for p in group1_params)


class _StopBeforeTraining(Exception):
    pass


def _matmul_rotation(tensor, rot_mat, K):
    return tensor @ rot_mat


@pytest.mark.llm
class TestResolveTrainerCls:
    """Tests for the default trainer selection in ``apply_fine_tuning``."""

    _FALLBACK_WARNING = "No custom trainer was provided and no trainable rotation matrices"

    def _rotated_model(self):
        model = _TwoGroupToyModel()
        parametrize.register_parametrization(
            module=model.q_proj,
            tensor_name="weight",
            parametrization=RotationWeightParametrization(
                rot_mat=nn.Parameter(torch.eye(4)),
                rot_func=_matmul_rotation,
                axis=1,
                K=None,
            ))
        return model

    def _fine_tune(self, model, max_steps):
        model.config = SimpleNamespace()
        apply_fine_tuning(
            model=model,
            tokenizer=None,
            train_dataset=None,
            collate_fn=None,
            extra_args=["--max_steps", str(max_steps)])

    def test_no_rotations_defaults_to_generalized_trainer(self):
        assert _resolve_trainer_cls(_TwoGroupToyModel(), None) is GeneralizedTrainer

    def test_trainable_rotations_default_to_rotation_trainer(self):
        assert _resolve_trainer_cls(self._rotated_model(), None) is RotationTrainer

    def test_explicit_trainer_is_kept(self):
        parse_custom_trainer(_LLM_PLUGIN_SPEC)
        trainer_cls = TRAINER_REGISTRY.get("two_group_optimizer_trainer")
        assert _resolve_trainer_cls(self._rotated_model(), trainer_cls) is trainer_cls

    def test_fallback_warns_when_training(self, monkeypatch):

        def stop(model):
            raise _StopBeforeTraining

        # Stop right after the warning, before any optimizer is built.
        monkeypatch.setattr(rotation_optimization, "remove_hooks", stop)
        with pytest.warns(UserWarning, match=self._FALLBACK_WARNING):
            with pytest.raises(_StopBeforeTraining):
                self._fine_tune(_TwoGroupToyModel(), max_steps=1)

    def test_fallback_silent_when_skipping_training(self):
        # max_steps=0 is what --load-checkpoint uses to skip training.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._fine_tune(_TwoGroupToyModel(), max_steps=0)
        assert not any(self._FALLBACK_WARNING in str(w.message) for w in caught)


@pytest_cases.fixture(
    ids=[
        "mistral-kv-quant-fx-sdpa",
        "mistral-kv-quant-functional-sdpa",
        "mistral-kv-quant-eager-sdpa"],
    params=[
        {
            "model": "hf-internal-testing/tiny-random-MistralForCausalLM",
            "act_calibration": False,
            "input_quant_granularity": "per_row",
            "attn_quant_granularity": "per_group",
            "input_group_size": 32,
            "input_scale_type": "dynamic",
            "input_quant_type": "sym",
            "quant_sdpa": "fx",
            "attn_quant_config": "kv",
            "attn_quant_type": "asym"},
        {
            "model": "hf-internal-testing/tiny-random-MistralForCausalLM",
            "act_calibration": False,
            "input_quant_granularity": "per_row",
            "attn_quant_granularity": "per_group",
            "input_group_size": 32,
            "input_scale_type": "dynamic",
            "input_quant_type": "sym",
            "quant_sdpa": "functional",
            "attn_quant_config": "kv",
            "attn_quant_type": "asym"},
        {
            "model": "hf-internal-testing/tiny-random-MistralForCausalLM",
            "act_calibration": False,
            "input_quant_granularity": "per_row",
            "attn_quant_granularity": "per_group",
            "input_group_size": 32,
            "input_scale_type": "dynamic",
            "input_quant_type": "sym",
            "quant_sdpa": "eager",
            "attn_quant_config": "kv",
            "attn_quant_type": "asym"},])
def layer_args_hyperparam(default_run_args, request):
    yield process_args_and_metrics(default_run_args, request.param)


@pytest.mark.llm
@jit_disabled_for_dynamic_quant_act()
def test_small_models_quant_layer_hyperparam(caplog, layer_args_hyperparam, main):
    from brevitas.nn import QuantScaledDotProductAttention as QuantSDPA
    from brevitas.proxy.groupwise_int_runtime_quant import GroupwiseActQuantProxyFromInjector
    caplog.set_level(logging.INFO)
    args, _, _ = layer_args_hyperparam

    use_dynamo = dynamo_required(args)

    if platform.system() == 'Windows' and use_dynamo:
        pytest.skip("Skipping dynamo + Windows")

    _, model = main(args)
    quant_sdpa = []
    for m in model.modules():
        if isinstance(m, QuantSDPA):
            quant_sdpa.append(m)

    first_sdpa = quant_sdpa[0]

    # Check that Q/Softmax quantization is disabled
    assert first_sdpa.q_scaled_quant.act_quant.fused_activation_quant_proxy is None
    assert first_sdpa.attn_output_weights_quant.act_quant.fused_activation_quant_proxy is None
    # NOTE: We assume that asym == unsigned. This might change in the future.
    assert not first_sdpa.v_quant.act_quant.is_signed
    assert not first_sdpa.k_transposed_quant.act_quant.is_signed
    # Check for groupwise activation quantization
    assert isinstance(first_sdpa.v_quant.act_quant, GroupwiseActQuantProxyFromInjector)
    assert isinstance(first_sdpa.k_transposed_quant.act_quant, GroupwiseActQuantProxyFromInjector)
    assert first_sdpa.v_quant.act_quant.group_size == args.input_group_size
    assert first_sdpa.k_transposed_quant.act_quant.group_size == args.input_group_size
    # Functional quantization uses one shared quant block for everything
    if args.quant_sdpa == "fx" or args.quant_sdpa == "eager":
        assert len(quant_sdpa) == 2
    elif args.quant_sdpa == "functional":
        assert len(quant_sdpa) == 1


@pytest_cases.fixture(
    ids=[
        "qcdq-asym",
        "qcdq-sym",],
    params=[
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "quantize_weight_zero_point": True,
            "quantize_input_zero_point": True,
            "export_target": "onnx_qcdq",},
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "weight_quant_type": "sym",
            "input_quant_type": "sym",
            "export_target": "onnx_qcdq",},])
def onnx_export_args(default_run_args, request):
    yield process_args_and_metrics(default_run_args, request.param)


@pytest.mark.onnx_export
@jit_disabled_for_export()
def test_small_models_onnx_export(caplog, onnx_export_args, main):
    caplog.set_level(logging.INFO)
    args, _, _ = onnx_export_args
    main(args)
    onnx.load(os.path.join(args.export_prefix, "model.onnx"))
    shutil.rmtree(args.export_prefix)


@pytest_cases.fixture(
    ids=["auto", "float16", "bfloat16"],
    params=[
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "eval": False,
            "dtype": "auto"},
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "eval": False,
            "dtype": "float16"},
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "eval": False,
            "dtype": "float16"},])
def dtype_args(default_run_args, request):
    yield process_args_and_metrics(default_run_args, request.param)


@pytest.mark.llm
def test_small_models_dtype(caplog, dtype_args, main):
    caplog.set_level(logging.INFO)
    args, _, _ = dtype_args
    _, model = main(args)
    # "auto" dtype for "hf-internal-testing/tiny-random-LlamaForCausalLM" is float32
    expected_dtype = torch.float32 if args.dtype == "auto" else getattr(torch, args.dtype)
    dtype = next(model.parameters()).dtype
    assert expected_dtype == dtype, f"Expected dtype of the model parameters to be {expected_dtype} but got {dtype}."


@pytest.mark.llm
@pytest_cases.parametrize_with_cases("args_layer_count_and_ppl", cases=LLMRotationOptimizationCases)
def test_small_models_rotation_optimization_ppl(caplog, args_layer_count_and_ppl, main):
    if platform.system() != "Linux":
        pytest.skip("Skipping dynamo + windows/macos")
    # Tolerances are stricter for this test, to ensure that it does not pass
    # with non-optimized quantized perplexities
    RTOL_ROT, ATOL_ROT = 1e-05, 2.
    caplog.set_level(logging.INFO)
    args, extra_args, exp_metrics = args_layer_count_and_ppl
    # Drop the unnecesary entries from exp_metrics
    del exp_metrics["exp_layer_types_count"]
    results, _ = main(args, extra_args)
    # NOTE: PPL expectations remain checked; additional EAR/KLD results are ignored.
    assert_metrics(results, exp_metrics, atol=ATOL_ROT, rtol=RTOL_ROT, strict=False)


@pytest.mark.llm
@pytest_cases.parametrize_with_cases("args_layer_count_and_ppl", cases=LLMRotationOptimizationCases)
def test_small_models_rotation_optimization_layer_count(caplog, args_layer_count_and_ppl, main):
    if platform.system() != "Linux":
        pytest.skip("Skipping dynamo + windows/macos")
    caplog.set_level(logging.INFO)
    args, extra_args, exp_metrics = args_layer_count_and_ppl
    with patch('brevitas_examples.llm.main.fuse_parametrizations', lambda model: model):
        _, model = main(args, extra_args)
    assert_layer_types_count(model, exp_metrics["exp_layer_types_count"])


@pytest.mark.llm
def test_small_models_rotation_dtype(default_run_args, main):
    if platform.system() != "Linux":
        pytest.skip("Skipping dynamo + windows/macos")
    # Mirror of the usual setup (bfloat16 model, float32 rotations) to stay on the float32 CPU
    # path of the other rotation tests. Quantization casts the whole model to float32, but the
    # trainable rotations must still reach training in the requested dtype.
    args = default_run_args
    args.update(
        model="hf-internal-testing/tiny-random-LlamaForCausalLM",
        dtype="float32",
        eval=False,
        act_calibration=False,
        weight_bit_width=4,
        input_bit_width=None,
        replace_rmsnorm=True,
        rotation="fused_no_fx",
        fine_tune=True,
        nsamples_rot_calibration=2,
        rotation_dtype="bfloat16")
    rotation_dtypes = set()

    def record_rotation_dtypes(model, **kwargs):
        rotation_dtypes.update(
            rotation.dtype for rotation in extract_trainable_rotation_matrices(model))

    with patch('brevitas_examples.llm.main.apply_fine_tuning', record_rotation_dtypes):
        main(args)
    assert rotation_dtypes == {torch.bfloat16}


@pytest.mark.llm
@pytest_cases.parametrize("use_distillation_loss", [False, True], ids=["ce", "distillation"])
def test_small_models_fine_tune_default_trainer(default_run_args, main, use_distillation_loss):
    # Without --rotation and --custom-trainer, all model parameters are fine-tuned
    # with GeneralizedTrainer and the HuggingFace Trainer's default optimizer.
    args = default_run_args
    args.update(
        model="hf-internal-testing/tiny-random-LlamaForCausalLM",
        eval=False,
        act_calibration=False,
        weight_bit_width=4,
        input_bit_width=None,
        fine_tune=True,
        nsamples_rot_calibration=2)
    extra_args = [
        "--max_steps", "2", "--per_device_train_batch_size", "1", "--learning_rate", "1e-3"]
    if use_distillation_loss:
        extra_args += ["--use_distillation_loss", "True", "--gamma", "0.0"]
    trainers = []
    train = GeneralizedTrainer.train

    def record_trainer(self, *args, **kwargs):
        trainers.append(self)
        return train(self, *args, **kwargs)

    with patch.object(GeneralizedTrainer, "train", record_trainer):
        with pytest.warns(UserWarning, match="No custom trainer was provided"):
            main(args, extra_args)
    trainer, = trainers
    assert type(trainer) is GeneralizedTrainer
    assert trainer.state.global_step == 2
    # Unwrap accelerate's AcceleratedOptimizer, if present
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    assert type(optimizer) is torch.optim.AdamW
    # No parameter was frozen before building the default optimizer
    optimized_params = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert optimized_params == {id(p) for p in trainer.model.parameters()}
    assert (trainer.teacher_model is not None) == use_distillation_loss


@pytest.mark.llm
@pytest_cases.parametrize(
    "kwargs",
    [
        {
            "yaml_file_path": "./tests/brevitas_examples/llm/test_template.yml",
            "expected_extra_args": ["--learning_rate", "1.5", "--lr_scheduler_type", "cosine"],},],
    ids=lambda kwargs: kwargs["yaml_file_path"])
def test_parse_yaml_trainer_arguments(caplog, kwargs):
    caplog.set_level(logging.INFO)
    yaml_file_path = kwargs["yaml_file_path"]
    expected_extra_args = kwargs["expected_extra_args"]
    extra_args_keys = [expected_extra_args[i][2:] for i in range(0, len(expected_extra_args), 2)]

    def quantize_llm_assert_args(args, extra_args=None):
        for key in extra_args_keys:
            assert key not in vars(args), f"Key {key} should not be known by the parser"
        assert extra_args == expected_extra_args, f"Expected extra arguments {expected_extra_args} but got {extra_args}"
        parse_rotation_optimization_args(extra_args=extra_args, trainer_cls=GeneralizedTrainer)

    # Run the argument parsing logic of the LLM entrypoint
    with patch("brevitas_examples.llm.main.quantize_llm", quantize_llm_assert_args):
        with patch("brevitas_examples.llm.main.sys.argv", ["main.py", "--config", yaml_file_path]):
            llm_main()


@pytest_cases.fixture(
    ids=["lighteval", "lighteval_rotations", "lm_eval", "lm_eval_rotations"],
    params=[
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "eval": False,
            "few_shot_eval": "lighteval",
            "few_shot_override_batch_size": 16,
            "few_shot_limit": 16,
            "few_shot_tasks": [
                "arc:challenge|0",
                "winogrande|0",
                "arc:easy|0",
                "hellaswag|0",],
            "few_shot_zeroshot": True,
            "imports": ["lighteval"],
            "all_acc": 0.375,},
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "rotation": "fused_no_fx",
            "replace_rmsnorm": True,
            "eval": False,
            "few_shot_eval": "lighteval",
            "few_shot_override_batch_size": 16,
            "few_shot_limit": 16,
            "few_shot_tasks": [
                "arc:challenge|0",
                "winogrande|0",
                "arc:easy|0",
                "hellaswag|0",],
            "few_shot_zeroshot": True,
            "imports": ["lighteval"],
            "all_acc": 0.375,},
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "eval": False,
            "few_shot_eval": "lm_eval",
            "few_shot_override_batch_size": 16,
            "few_shot_limit": 16,
            "few_shot_tasks": ["arc_challenge", "winogrande", "piqa", "hellaswag"],
            "few_shot_zeroshot": True,
            "imports": ["lm_eval"],
            "all_acc": 0.375,},
        {
            "model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
            "no_quantize": True,
            "rotation": "fused_no_fx",
            "replace_rmsnorm": True,
            "eval": False,
            "few_shot_eval": "lm_eval",
            "few_shot_override_batch_size": 16,
            "few_shot_limit": 16,
            "few_shot_tasks": ["arc_challenge", "winogrande", "piqa", "hellaswag"],
            "few_shot_zeroshot": True,
            "imports": ["lm_eval"],
            "all_acc": 0.375,},])
def few_shot_eval_args(default_run_args, request):
    # Skip cases for which the LM evaluation library has not been installed
    for lib in request.param["imports"]:
        pytest.importorskip(lib, reason=f"`{lib}` needs to be installed.")
    del request.param["imports"]

    yield process_args_and_metrics(
        default_run_args, request.param, extra_keys=["imports", "all_acc"])


@pytest.mark.few_shot
def test_few_shot_eval(caplog, few_shot_eval_args, main):
    caplog.set_level(logging.INFO)
    args, _, exp_metrics = few_shot_eval_args

    results, _ = main(args)

    # Verify that LM eval metrics match. `strict` is set to False, as
    # only a subset of metrics are checked.
    assert_metrics(results, exp_metrics, atol=ATOL_ACC, rtol=RTOL_ACC, strict=False)


@pytest.mark.llm
def test_rmsnorm_patch_context_manager(caplog):
    """Test that rmsnorm_patch correctly replaces RMSNorm modules on enter
    and restores original modules on exit."""
    from transformers import AutoModelForCausalLM

    caplog.set_level(logging.INFO)

    model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, local_files_only=True)
    config = model.config

    # Discover what RMSNorm classes the model uses before patching
    original_rmsnorm_classes = tuple(
        set(type(m) for m in model.modules() if 'RMS' in type(m).__name__))
    assert len(original_rmsnorm_classes) > 0, "Model should contain at least one RMSNorm class"

    # Collect original module types for all RMSNorm layers before the context manager
    rmsnorm_modules_before = {
        name: type(m) for name, m in model.named_modules() if 'RMS' in type(m).__name__}
    for name, cls in rmsnorm_modules_before.items():
        assert cls in original_rmsnorm_classes, (
            f"Before context manager: {name} should be an original RMSNorm type, got {cls}")
        assert cls is not torch.nn.RMSNorm, (
            f"Before context manager: {name} should not be torch.nn.RMSNorm")

    # Enter the context manager and check that modules are replaced with torch.nn.RMSNorm
    patcher = rmsnorm_patch(model, config, enabled=True)
    patcher.__enter__()
    model_during = patcher.model

    rmsnorm_modules_during = {
        name: type(m) for name, m in model_during.named_modules() if 'RMS' in type(m).__name__}
    assert len(rmsnorm_modules_during) == len(rmsnorm_modules_before), (
        "Number of RMSNorm modules should be the same during the context manager")
    for name, cls in rmsnorm_modules_during.items():
        assert cls is torch.nn.RMSNorm, (
            f"During context manager: {name} should be torch.nn.RMSNorm, got {cls}")

    # Exit the context manager and check that original modules are restored
    patcher.__exit__(None, None, None)
    model_after = patcher.model

    rmsnorm_modules_after = {
        name: type(m) for name, m in model_after.named_modules() if 'RMS' in type(m).__name__}
    assert len(rmsnorm_modules_after) == len(rmsnorm_modules_before), (
        "Number of RMSNorm modules should be the same after the context manager")
    for name, cls in rmsnorm_modules_after.items():
        assert cls in original_rmsnorm_classes, (
            f"After context manager: {name} should be restored to original type, got {cls}")
        assert cls is not torch.nn.RMSNorm, (
            f"After context manager: {name} should not be torch.nn.RMSNorm")


@pytest.mark.llm
def test_fix_rewriter_remaps_by_storage_and_rejects_meta():
    """fix_rewriter maps rewriters across two versions of a model sharing the weight storage (as
    the eager and the FX models do). Offloaded (meta) weights all have data_ptr() == 0 and cannot
    be matched: fix_rewriter must raise instead of silently remapping to the wrong module."""

    class Rewriter:

        def __init__(self, module):
            self.old_module_instance = module

    eager = nn.Sequential(nn.Linear(16, 32), nn.Linear(32, 16), nn.Linear(64, 16))
    other = nn.Sequential(*[nn.Linear(1, 1) for _ in range(3)])
    for i in range(3):
        other[i].weight = nn.Parameter(eager[i].weight.data)

    rewriters = fix_rewriter([Rewriter(m) for m in other], eager, 'weight')
    assert [r.old_module_instance for r in rewriters] == list(eager)

    for m in list(eager) + list(other):
        m.weight = nn.Parameter(torch.empty_like(m.weight, device='meta'))
    with pytest.raises(RuntimeError, match="meta device"):
        fix_rewriter([Rewriter(other[2])], eager, 'weight')


@pytest.mark.llm
def test_remove_hooks_restores_class_forward():
    """accelerate restores the original forward as an instance attribute when removing its hooks, which
    changes how dynamo exports the modules: remove_hooks must leave the class forward in place, while
    keeping a forward that was set on purpose before the hooks."""

    def custom_forward(x):
        return x

    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    model[1].forward = custom_forward
    for module in model.modules():
        add_hook_to_module(module, AlignDevicesHook(execution_device='cpu'))
    remove_hooks(model)
    assert 'forward' not in model.__dict__
    assert 'forward' not in model[0].__dict__
    assert model[1].forward is custom_forward
