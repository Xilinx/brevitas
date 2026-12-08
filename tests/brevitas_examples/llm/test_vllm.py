# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
import os
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import pytest
import yaml

from brevitas_examples.llm.benchmark.llm_benchmark import LLMEntryPointUtils
from brevitas_examples.llm.eval_vllm import _parallel_sizes
from brevitas_examples.llm.eval_vllm import evaluate
from brevitas_examples.llm.eval_vllm import parse_eval_args
from brevitas_examples.llm.llm_args import create_args_parser
from brevitas_examples.llm.llm_args import validate

pytestmark = pytest.mark.llm

INT_PER_ROW_INPUT = [
    '--input-bit-width',
    '8',
    '--input-scale-type',
    'dynamic',
    '--input-quant-granularity',
    'per_row']
FP8_PER_ROW_INPUT = INT_PER_ROW_INPUT + ['--input-quant-format', 'float_ocp_e4m3']
KV_QUANT = ['--quant-sdpa', 'eager', '--attn-quant-config', 'kv']


def write_eval_config(tmp_path, **config):
    path = tmp_path / 'eval.yaml'
    path.write_text(yaml.dump(config))
    return str(path)


def parse_llm_args(*args):
    return create_args_parser().parse_args(list(args))


def parse_benchmark_args(tmp_path, *args):
    """Arguments of a benchmark job, which evaluates its vLLM export."""
    return LLMEntryPointUtils.argument_parser.parse_args([
        '--export-target',
        'vllm',
        '--vllm-eval-config',
        write_eval_config(tmp_path, backend='lm_eval'),
        *args])


@pytest.mark.parametrize(
    'extra_args, error',
    [
        (['--quantize-first-last-layer'], None),
        (['--rotation', 'layerwise', '--rotation-block-size', '32'], None),
        (KV_QUANT + ['--input-bit-width', '8', '--act-calibration'], None),
        (FP8_PER_ROW_INPUT, None),
        (['--rotation-layers-to-expand', 'down_proj'], 'expanded rotations'),
        (['--quant-sdpa', 'fx'], '--quant-sdpa eager'),
        (['--quant-sdpa', 'eager'], 'softmax output'),
        (KV_QUANT + FP8_PER_ROW_INPUT, 'static per-tensor'),
        (INT_PER_ROW_INPUT, 'float formats'),],
    ids=[
        'first_last_layer',
        'block_online_rotation',
        'kv_quant',
        'fp8_per_row_input',
        'expanded_rotation',
        'fx_sdpa',
        'softmax_quant',
        'dynamic_attn',
        'int_per_row_input'])
def test_vllm_export_validation(extra_args, error):
    args = parse_llm_args('--export-target', 'vllm', *extra_args)
    if error is None:
        validate(args)
    else:
        with pytest.raises(AssertionError, match=error):
            validate(args)


@patch('brevitas_examples.llm.benchmark.llm_benchmark.check_vllm_eval_env')
def test_vllm_eval_config_validation(check_vllm_eval_env, tmp_path):
    args = parse_benchmark_args(tmp_path)
    LLMEntryPointUtils.validate(args)

    args.export_target = None
    with pytest.raises(AssertionError, match='--export-target vllm'):
        LLMEntryPointUtils.validate(args)

    # An invalid evaluation configuration must fail before any benchmark job starts
    args.export_target = 'vllm'
    args.vllm_eval_config = write_eval_config(tmp_path, tasks=['arc_easy'])
    with pytest.raises(ValueError, match='--backend must be specified'):
        LLMEntryPointUtils.validate(args)


@pytest.mark.parametrize(
    'config, error',
    [
        ({
            'tasks': ['arc_easy']}, '--backend must be specified'),
        ({
            'backend': 'lmeval'}, 'Invalid backend'),
        ({
            'backend': 'lm_eval', 'parallelism': 'dta'}, 'Invalid parallelism'),
        ({
            'backend': 'lm_eval', 'unknown_option': 1}, 'unrecognized arguments'),
        ({
            'backend': 'lighteval', 'cpu_offload_gb': 16}, 'only by the lm_eval backend'),],
    ids=[
        'missing_backend', 'mistyped_backend', 'mistyped_parallelism', 'unknown_option', 'offload'])
def test_parse_eval_args_invalid(tmp_path, config, error):
    with pytest.raises(ValueError, match=error):
        parse_eval_args(['--config', write_eval_config(tmp_path, **config)])


@pytest.mark.parametrize(
    'parallelism, data_parallel_size, pipeline_parallel_size', [(None, 1, 1), ('data', 8, 1),
                                                                ('pipeline', 1, 8)])
def test_parallelism_uses_visible_gpus(
        tmp_path, parallelism, data_parallel_size, pipeline_parallel_size):
    config = write_eval_config(tmp_path, backend='lm_eval', parallelism=parallelism)
    with patch('torch.cuda.device_count', return_value=8):
        sizes = _parallel_sizes(parse_eval_args(['--config', config]))
    assert sizes == {
        'data_parallel_size': data_parallel_size, 'pipeline_parallel_size': pipeline_parallel_size}


@pytest.fixture
def vllm_eval_run():
    """Replace the quantization and evaluation subprocesses."""

    def run(cmd, **kwargs):
        if 'brevitas_examples.llm.benchmark.vllm_job' in cmd:
            with open(cmd[3]) as f:
                args = yaml.safe_load(f)
            with open(os.path.join(args['export_prefix'], 'brevitas_config.json'), 'w') as f:
                f.write('{}')
            with open(cmd[4], 'w') as f:
                json.dump({'quant_ppl': 10.0}, f)
            return subprocess.CompletedProcess(cmd, 0)
        # The export exists while vLLM runs, and its metrics are stored in the output folder
        assert os.path.isfile(os.path.join(cmd[cmd.index('--model') + 1], 'brevitas_config.json'))
        output_dir = cmd[cmd.index('--output-dir') + 1]
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump({'arc_easy_acc,none': 0.5}, f)
        return subprocess.CompletedProcess(cmd, 0)

    with patch('brevitas_examples.llm.benchmark.llm_benchmark.subprocess.run',
               side_effect=run) as run_mock:
        yield run_mock


@pytest.mark.parametrize('keep_export', [False, True], ids=['delete_export', 'keep_export'])
def test_vllm_eval_in_benchmark_job(tmp_path, vllm_eval_run, keep_export):
    args = parse_benchmark_args(tmp_path, *(['--vllm-eval-keep-export'] if keep_export else []))
    job_folder = str(tmp_path / 'job')
    os.makedirs(job_folder)

    results, model = LLMEntryPointUtils.entrypoint_main(args, job_folder=job_folder)

    job = vllm_eval_run.call_args_list[0].args[0]
    assert job[:3] == [sys.executable, '-m', 'brevitas_examples.llm.benchmark.vllm_job']
    cmd = vllm_eval_run.call_args.args[0]
    assert cmd[:3] == [sys.executable, '-m', 'brevitas_examples.llm.eval_vllm']
    assert cmd[cmd.index('--config') + 1] == args.vllm_eval_config[0]
    assert cmd[cmd.index('--model') + 1] == os.path.join(job_folder, 'vllm_export')
    assert cmd[cmd.index('--output-dir') + 1] == os.path.join(job_folder, 'vllm_eval')
    assert model is None
    assert results == {'quant_ppl': 10.0, 'vllm_arc_easy_acc,none': 0.5}
    assert os.path.isdir(os.path.join(job_folder, 'vllm_export')) == keep_export
    assert args.export_prefix is None


def test_vllm_evaluation_runs_all_configs(tmp_path, vllm_eval_run):
    args = parse_benchmark_args(tmp_path)
    second = tmp_path / 'second.yaml'
    second.write_text(yaml.safe_dump({'backend': 'lm_eval'}))
    args.vllm_eval_config.append(str(second))
    job_folder = tmp_path / 'job'
    job_folder.mkdir()

    results, _ = LLMEntryPointUtils.entrypoint_main(args, job_folder=str(job_folder))

    assert results['vllm_arc_easy_acc,none'] == 0.5
    calls = [call.args[0] for call in vllm_eval_run.call_args_list]
    assert len(calls) == 3
    assert [cmd[cmd.index('--config') + 1] for cmd in calls[1:]] == args.vllm_eval_config


def test_vllm_job_runner_forwards_args(tmp_path, monkeypatch):
    from brevitas_examples.llm.benchmark import vllm_job

    args_path = tmp_path / 'args.yaml'
    results_path = tmp_path / 'results.json'
    args_path.write_text(yaml.safe_dump({'model': 'example', 'export_prefix': 'export'}))
    module = ModuleType('brevitas_examples.llm.main')
    seen = []

    def quantize(args, extra_args):
        seen.append((args.model, args.export_prefix, extra_args))
        return {'quant_ppl': 10.0}, None

    module.quantize_llm = quantize
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        sys, 'argv', ['vllm_job', str(args_path), str(results_path), '--foo', 'bar'])
    vllm_job.main()
    assert seen == [('example', 'export', ['--foo', 'bar'])]
    assert json.loads(results_path.read_text()) == {'quant_ppl': 10.0}


@pytest.mark.parametrize('existing_nltk', [False, True])
def test_vllm_eval_nltk_cache(tmp_path, monkeypatch, existing_nltk):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'brevitas_config.json').write_text('{}')
    args = parse_eval_args([
        '--config',
        write_eval_config(tmp_path, backend='lm_eval'),
        '--model',
        str(model),
        '--output-dir',
        str(tmp_path / 'eval')])
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    if existing_nltk:
        monkeypatch.setenv('NLTK_DATA', 'first:second')
    else:
        monkeypatch.delenv('NLTK_DATA', raising=False)
    monkeypatch.setattr(
        'brevitas_examples.llm.eval_vllm.run_lm_eval', lambda *args: {'results': {}})

    evaluate(args)

    if existing_nltk:
        assert os.environ['NLTK_DATA'] == 'first:second'
    else:
        cache = tmp_path / 'cache' / 'nltk_data'
        assert os.environ['NLTK_DATA'] == str(cache)
        assert cache.is_dir()
        assert cache.stat().st_mode & 0o777 == 0o700


def test_vllm_eval_deletes_export_on_failure(tmp_path, vllm_eval_run):
    run = vllm_eval_run.side_effect

    def fail_eval(cmd, **kwargs):
        if 'brevitas_examples.llm.eval_vllm' in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return run(cmd, **kwargs)

    vllm_eval_run.side_effect = fail_eval
    args = parse_benchmark_args(tmp_path)
    job_folder = str(tmp_path / 'job')
    os.makedirs(job_folder)

    with pytest.raises(subprocess.CalledProcessError):
        LLMEntryPointUtils.entrypoint_main(args, job_folder=job_folder)

    assert os.listdir(job_folder) == []
