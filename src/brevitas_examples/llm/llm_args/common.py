# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from argparse import ArgumentParser
from argparse import ArgumentTypeError
from argparse import Namespace
from typing import List
from typing import Optional
from warnings import warn

from brevitas_examples.common.parse_utils import add_bool_arg
from brevitas_examples.common.parse_utils import create_entrypoint_args_parser
from brevitas_examples.common.parse_utils import quant_format_validator
from brevitas_examples.llm.gguf_export.search import MAGNITUDE_FORMS
from brevitas_examples.llm.gguf_export.search import SCALE_PLACEMENTS
from brevitas_examples.llm.gguf_export.search import SCOPES
from brevitas_examples.llm.llm_args.calibrate import GridOptimizationArgumentParser

# Export targets that do not require the (optional) `gguf` dependency
BASE_EXPORT_TARGETS = [
    None,
    'vllm',
    'shark',
    'onnx_qcdq',
    'sharded_torchmlir_group_weight',
    'sharded_packed_torchmlir_group_weight']


def lazy_validate_export_target(value: str):
    """Validate --export-target; lazily importing GGUF export targets"""
    if value in BASE_EXPORT_TARGETS:
        return value
    if value.startswith('gguf:'):
        from brevitas_examples.llm.gguf_export.targets import GGUF_EXPORT_TARGETS
        if value in GGUF_EXPORT_TARGETS:
            return value
        raise ArgumentTypeError(
            f"invalid --export-target {value!r}; expected one of {GGUF_EXPORT_TARGETS}")
    raise ArgumentTypeError(
        f"invalid --export-target {value!r}; expected one of "
        f"{sorted(t for t in BASE_EXPORT_TARGETS if t is not None)} or 'gguf:<ftype>'")


def create_args_parser() -> ArgumentParser:
    parser = create_entrypoint_args_parser(description="LLM quantization")
    parser.add_argument(
        '--model',
        type=str,
        default="facebook/opt-125m",
        help='HF model name. Default: %(default)s.')
    parser.add_argument(
        '--custom-quantizer',
        type=str,
        default=None,
        help=
        'Override the quantization list and/or post-process the quantized model with a user-defined quantization plugin. The plugin can be a registered name or a .py file path followed by :plugin_name. Default: %(default)s.'
    )
    parser.add_argument(
        '--dtype',
        type=str,
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help='Data type for model. Default: %(default)s')
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Seed for sampling the calibration data. Default: %(default)s.')
    parser.add_argument(
        '--nsamples',
        type=int,
        default=128,
        help=
        'Number of calibration data samples. Set to -1 to load the entire dataset. Default: %(default)s.'
    )
    parser.add_argument(
        '--nsamples-rot-calibration',
        type=int,
        default=800,
        help='Number of calibration data samples for rotation. Default: %(default)d.')
    parser.add_argument(
        '--seqlen', type=int, default=2048, help='Sequence length. Default: %(default)s.')
    parser.add_argument(
        '--eval', action='store_true', help='Eval model PPL, EAR, and KLD on the chosen dataset.')
    parser.add_argument(
        '--eval-top-k',
        type=int,
        default=10,
        help='Number of tokens to evaluate EAR and KLD on. Default: %(default)s.')
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['wikitext2', 'c4', 'pile', 'fineweb', 'tulu3_sft'],
        default='wikitext2',
        help='Dataset to use for quantization (default: %(default)s)')
    parser.add_argument(
        '--dataset-eval-split',
        type=str,
        choices=['validation', 'test'],
        default='validation',
        help='Specify which split to use for the evaluation dataset (default: %(default)s)')
    parser.add_argument(
        '--gpxq-block-name',
        '--block-name',
        type=str,
        default=None,
        help=
        'Attribute for model blocks. Used for faster GPxQ optimization (if FX is not needed) and learned round (default: %(default)s)'
    )
    parser.add_argument(
        '--gpxq-buffer-device',
        type=str,
        choices=['cpu', 'same'],
        default='cpu',
        help=
        'Device for GPxQ buffers. "same" means using the same device for the buffer as the layer weights. Default: %(default)s.'
    )
    parser.add_argument(
        '--weight-bit-width', type=int, default=8, help='Weight bit width. Default: %(default)s.')
    parser.add_argument(
        '--weight-param-method',
        type=str,
        default='stats',
        choices=['stats', 'mse', 'hqo'],
        help='How scales/zero-point are determined. Default: %(default)s.')
    parser.add_argument(
        '--weight-scale-precision',
        type=str,
        default='float_scale',
        choices=['signed_float_scale', 'float_scale', 'po2_scale'],
        help='Whether scale is a float value or a po2. Default: %(default)s.')
    parser.add_argument(
        '--weight-quant-rescaling-init',
        type=float,
        default=None,
        help='Value to rescale weight quantization grid, None -> no rescaling. Default: %(default)s.'
    )
    parser.add_argument(
        '--weight-narrow-range',
        action="store_true",
        help='Use narrow range for weight quantization. Default: %(default)s.')
    parser.add_argument(
        '--weight-quant-type',
        type=str,
        default='sym',
        choices=['sym', 'asym'],
        help='Weight quantization type. Default: %(default)s.')
    parser.add_argument(
        '--weight-quant-format',
        type=quant_format_validator,
        default='int',
        help=
        'Weight quantization type. Either int or eXmY, with X+Y==weight_bit_width-1. It\'s possible to add float_ocp_ or float_fnuz_ before the exponent/mantissa bitwidth. Default: %(default)s.'
    )
    parser.add_argument(
        '--weight-quant-granularity',
        type=str,
        default='per_group',
        choices=['per_channel', 'per_tensor', 'per_group'],
        help='Granularity for scales/zero-point of weights. Default: %(default)s.')
    parser.add_argument(
        '--scale-rounding-func-type',
        type=str,
        default=None,
        choices=['round', 'ceil', 'floor', 'midmax'],
        help='Rounding function to use with Po2 scale. Default: %(default)s.')
    parser.add_argument(
        '--weight-group-dim',
        type=int,
        default=None,
        choices=[1, 0],
        help=
        'Override default group_dim for groupsize quantization, None -> layer-dependent. Default: %(default)s.'
    )
    parser.add_argument(
        '--weight-group-size',
        type=int,
        default=128,
        help='Group size for per_group weight quantization. Default: %(default)s.')
    parser.add_argument(
        '--quantize-weight-zero-point', action='store_true', help='Quantize weight zero-point.')
    parser.add_argument(
        '--input-bit-width',
        type=int,
        default=None,
        help='Input bit width, None -> disables input quantization. Default: %(default)s.')
    parser.add_argument(
        '--input-quant-format',
        type=quant_format_validator,
        default='int',
        help=
        'Input quantization type. Either int or eXmY, with X+Y==weight_bit_width-1. It\'s possible to add float_ocp_ or float_fnuz_ before the exponent/mantissa bitwidth. Default: %(default)s.'
    )
    parser.add_argument(
        '--input-param-method',
        type=str,
        default='stats',
        choices=['stats', 'mse'],
        help=
        'How scales/zero-point are determined. stats: percentile for static, absmax or minmax for dynamic. mse: grid-search the clipping range that minimises the quantization MSE, starting from absmax (sym) or minmax (asym); static int only. Default: %(default)s.'
    )
    parser.add_argument(
        '--input-scale-precision',
        type=str,
        default='float_scale',
        choices=['signed_float_scale', 'float_scale', 'po2_scale'],
        help='Whether input scale is a float value or a po2. Default: %(default)s.')
    parser.add_argument(
        '--input-scale-type',
        type=str,
        default='static',
        choices=['static', 'dynamic', 'no_scale'],
        help='Whether input scale is a static value or a dynamic value.')
    parser.add_argument(
        '--input-quant-type',
        type=str,
        default='asym',
        choices=['sym', 'asym'],
        help='Input quantization type. Default: %(default)s.')
    parser.add_argument(
        '--input-narrow-range',
        action="store_true",
        help='Use narrow range for input quantization. Default: %(default)s.')
    parser.add_argument(
        '--input-quant-granularity',
        type=str,
        default='per_tensor',
        choices=['per_tensor', 'per_row', 'per_group'],
        help='Granularity for scales/zero-point of inputs. Default: %(default)s.')
    parser.add_argument(
        '--input-group-size',
        type=int,
        default=64,
        help='Group size for per_group input quantization. Default: %(default)s.')
    parser.add_argument(
        '--attn-quant-config',
        type=str,
        default='qkvs',
        choices=['qkvs', 'qkv', 'kv'],
        help=
        'Decide which parts of attention should be quantized. "kv" will only quantize KV, "qkvs" will quantize all MatMuls in attention (QKV & Softmax output). Note: --quant-sdpa needs be set for this to have an effect. Default: %(default)s'
    )
    parser.add_argument(
        '--attn-bit-width',
        type=int,
        default=None,
        help='Attention bit width, None -> same as input. Default: %(default)s.')
    parser.add_argument(
        '--attn-quant-format',
        type=attn_quant_format_validator,
        default=None,
        help=
        'Attention quantization type. Either int or eXmY, with X+Y==weight_bit_width-1. It\'s possible to add float_ocp_ or float_fnuz_ before the exponent/mantissa bitwidth. None -> same as input. Default: %(default)s.'
    )
    parser.add_argument(
        '--attn-param-method',
        type=str,
        default=None,
        choices=['stats', 'mse'],
        help='How scales/zero-point are determined, None -> same as input. Default: %(default)s.')
    parser.add_argument(
        '--attn-scale-precision',
        type=str,
        default=None,
        choices=['signed_float_scale', 'float_scale', 'po2_scale'],
        help=
        'Whether input scale is a float value or a po2, None -> same as input. Default: %(default)s.'
    )
    parser.add_argument(
        '--attn-scale-type',
        type=None,
        default=None,
        choices=['static', 'dynamic', 'no_scale'],
        help=
        'Whether input scale is a static value or a dynamic value, None -> same as input. Default: %(default)s.'
    )
    parser.add_argument(
        '--attn-quant-type',
        type=str,
        default=None,
        choices=['sym', 'asym'],
        help='Input quantization type, None -> same as input. Default: %(default)s.')
    parser.add_argument(
        '--attn-quant-granularity',
        type=str,
        default=None,
        choices=['per_tensor', 'per_row', 'per_group'],
        help=
        'Granularity for scales/zero-point of inputs, None -> same as input. Default: %(default)s.')
    parser.add_argument(
        '--attn-group-size',
        type=int,
        default=None,
        help=
        'Group size for per_group input quantization, None -> same as input. Default: %(default)s.')
    parser.add_argument(
        '--learned-round-lr',
        type=float,
        default=5e-3,
        help='Learning rate for learned round parameter optimization. Default: %(default)s')
    parser.add_argument(
        '--learned-round-scale-lr',
        type=float,
        default=1e-2,
        help='Learning rate for scale optimization during round learning. Default: %(default)s')
    parser.add_argument(
        '--learned-round-scale-momentum',
        type=float,
        default=0.9,
        help='Learning rate for scale optimization during round learning. Default: %(default)s')
    parser.add_argument(
        '--learned-round-iters',
        type=int,
        default=200,
        help='Number of iterations for learned round. Default: %(default)s.')
    parser.add_argument(
        '--learned-round-scale',
        action='store_true',
        help='Learned scale factor together with round.')
    parser.add_argument(
        '--quantize-input-zero-point', action='store_true', help='Quantize input zero-point.')
    parser.add_argument(
        '--quantize-first-last-layer',
        action='store_true',
        help=
        'Quantize the first (embedding) and last nn.Linear layer. When not set, the embedding is '
        'left unquantized and the last layer weight quantizer is forced to None, overriding any '
        'definition from a custom quantizer.')
    parser.add_argument('--magr', action='store_true', help='Apply MagR.')
    parser.add_argument(
        '--magr-alpha', type=float, default=0.01, help='Alpha for MagR. Default: %(default)s.')
    parser.add_argument('--qronos', action='store_true', help='Apply Qronos.')
    parser.add_argument(
        '--qronos-alpha', default=1e-6, type=float, help='Alpha for Qronos. Default: %(default)s.')
    # Options of the GGUF solvers (--grid-opt-solver gguf-*). Every solver receives them,
    # and the others ignore them.
    parser.add_argument(
        '--grid-opt-magnitude',
        type=str,
        default='rms_quad',
        choices=MAGNITUDE_FORMS,
        help='GGUF solvers: the per-weight term the fit is weighed by, on top of the covariance '
        'of its input channel. rms_quad is sqrt(factor * mean(w^2) + w^2), with the mean over '
        '--grid-opt-magnitude-scope. Default: %(default)s.')
    parser.add_argument(
        '--grid-opt-magnitude-factor',
        type=float,
        default=1.0,
        help='GGUF solvers: the factor of --grid-opt-magnitude rms_quad. Default: %(default)s.')
    parser.add_argument(
        '--grid-opt-magnitude-scope',
        type=str,
        default='row',
        choices=SCOPES,
        help='GGUF solvers: what the mean square of --grid-opt-magnitude is taken over. '
        'shared_step, the groups sharing a scale step, requires a quantizer whose scales are '
        'quantized on a grid of their own; auto uses shared_step if available, block otherwise. '
        'Default: %(default)s.')
    parser.add_argument(
        '--grid-opt-sweep-steps',
        type=int,
        default=None,
        help='GGUF solvers: number of trial scales of a sweep. Default: the solver\'s own, 9 '
        'on each side of the absmax scale without a zero-point, 36 with one.')
    parser.add_argument(
        '--grid-opt-sweep-step',
        type=float,
        default=None,
        help='GGUF solvers: spacing of the trial scales of a sweep. Default: the solver\'s own, '
        '0.1 without a zero-point, 0.05 with one.')
    parser.add_argument(
        '--grid-opt-sweep-origin',
        type=float,
        default=-0.9,
        help='GGUF affine sweep: starting offset of the trial inverse scales. Default: %(default)s.'
    )
    parser.add_argument(
        '--grid-opt-scale-placement',
        type=str,
        default='sweep',
        choices=SCALE_PLACEMENTS,
        help='GGUF solvers, for a quantizer whose scales are stored on a grid of their own: '
        'place them there by their largest magnitude (absmax) or by a weighted sweep around '
        'it (sweep). Default: %(default)s.')
    parser.add_argument('--gptq', action='store_true', help='Apply GPTQ.')
    parser.add_argument('--gpfq', action='store_true', help='Apply GPFQ.')
    parser.add_argument(
        '--gpxq-act-order', action='store_true', help='Apply GPxQ activation ordering.')
    parser.add_argument(
        '--gpxq-use-quant-activations',
        action='store_true',
        help='Use quantized activations in GPxQ.')
    parser.add_argument(
        '--gpxq-use-grid-optimization',
        action='store_true',
        help='Use grid optimization with GPTQ or Qronos.')
    parser.add_argument(
        '--disable-create-weight-orig',
        action='store_true',
        help='Disable maintaining original weights for non-quant forward pass. Default: %(default)s.'
    )
    parser.add_argument(
        '--gpxq-max-accumulator-bit-width',
        type=int,
        default=None,
        help='Maximum accumulator bit width for GPxQ using AXE.')
    parser.add_argument(
        '--gpxq-max-accumulator-tile-size',
        type=int,
        default=None,
        help='Maximum accumulator tile size for GPxQ using AXE.')
    parser.add_argument(
        '--act-calibration', action='store_true', help='Apply activation calibration.')
    parser.add_argument(
        '--grid-optimization',
        action='store_true',
        help='Optimize the weight quantization grids on the calibration data (see --grid-opt-*).')
    parser.add_argument('--bias-corr', action='store_true', help='Apply bias correction.')
    parser.add_argument('--ln-affine-merge', action='store_true', help='Merge LN affine params.')
    parser.add_argument(
        '--convert-layernorm-to-rmsnorm', action='store_true', help='Merge LN affine params.')
    parser.add_argument(
        '--replace-rmsnorm', action='store_true', help='Replace HF RMSNorms with Torch one.')
    parser.add_argument('--no-quantize', action='store_true', help='Disable quantization.')
    parser.add_argument(
        '--scaling-min-val',
        type=float,
        default=1e-4,
        help='Minimum value to clamp scale to when using bf16 or fp16 quantization.')
    parser.add_argument(
        '--quant-sdpa',
        type=str,
        choices=['eager', 'functional', 'fx'],
        default=None,
        help='Define how to quantize SDPA. (default: %(default)s)')
    parser.add_argument(
        '--eager-quant-sdpa-class',
        type=str,
        default='auto',
        help=
        'If quant_sdpa is eager, specify the name of the attention class. (default: %(default)s)')
    parser.add_argument(
        '--weight-equalization',
        action='store_true',
        help='Apply weight equalization. Relevant to ReLU based models (e.g. OPT).')
    parser.add_argument(
        '--rotation',
        type=str,
        default=None,
        choices=['fx', 'layerwise', 'fused_no_fx'],
        help='Apply graph rotation equalization')
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        default=False,
        help="Enable the training / fine-tuning pipeline. When used with "
        "--rotation, rotation matrices are parametrized and optimized. "
        "When used without --rotation, a custom trainer plugin can "
        "fine-tune all model weights (default: %(default)s).",
    )
    parser.add_argument(
        "--optimize-rotations",
        action="store_true",
        default=False,
        dest="optimize_rotations",
        help="Deprecated: use --fine-tune instead. Implies --fine-tune "
        "(default: %(default)s).",
    )
    parser.add_argument(
        '--custom-trainer',
        type=str,
        default=None,
        help='Path to a custom training plugin, in the format '
        '"path/to/plugin.py:config_name". The plugin .py file should register a '
        'custom Trainer class into the TRAINER_REGISTRY. The Trainer class may '
        'expose a "training_args_cls" class attribute to customise the training '
        'arguments (including the optimizer setup via "optimizer_scheduler_args"); '
        'otherwise the LLM example defaults are used. Implies --fine-tune. '
        'Default: %(default)s.',
    )
    parser.add_argument(
        '--rotation-mode',
        default='had',
        choices=['had', 'ort'],
        help=
        'If GraphRotation is enabled, decide how to compute the random rotation matrix that is fully fused. Online or partial rotation will always be Hadamard'
    )
    parser.add_argument(
        '--rotation-dtype',
        type=str,
        default=None,
        choices=['float32', 'float16', 'bfloat16'],
        help='Data type for rotation matrices; None will use model dtype. Default: %(default)s')
    parser.add_argument(
        '--rotation-orphan-sink',
        action="store_true",
        help=
        'If GraphRotation is enabled, decide wheter to add standalone hadamard matrices for the unfused layers'
    )
    parser.add_argument(
        '--rotation-sdpa-regions',
        action="store_true",
        help='If GraphRotation is enabled, decide wheter to equalize across SDPA')
    parser.add_argument(
        '--rotation-layers-to-expand',
        type=str,
        default=[],
        nargs='*',
        help='A list of module names to expand with hadamard rotation. Default: %(default)s')
    parser.add_argument(
        '--expansion-step',
        type=int,
        default=1,
        help=
        'When layer expansion is set, decide how much to increase the layer sizes. Default: %(default)s'
    )
    parser.add_argument(
        '--rotation-block-size',
        type=int,
        default=None,
        help='Perform blockwise rotations when possible. Default: %(default)s')
    parser.add_argument(
        '--disable-block-rotation-for-fused',
        action='store_true',
        help='Disable block rotations when using fused rotations. Default: %(default)s')
    parser.add_argument('--svd-quant', action='store_true', help='Apply SVDQuant.')
    parser.add_argument(
        '--svd-quant-rank',
        type=int,
        default=32,
        help='Rank to use for SVDQuant (default: %(default)s).')
    parser.add_argument(
        '--svd-quant-iters',
        type=int,
        default=1,
        help='Number of iterations to use for SVDQuant (default: %(default)s).')
    parser.add_argument(
        '--act-equalization',
        default=None,
        choices=[None, 'layerwise', 'fx'],
        help='Apply activation equalization (SmoothQuant). Layerwise introduces standalone mul nodes,'
        'while fx merges them whenever possible into previous tensors, which is possible on ReLU based models (e.g. OPT).'
    )
    parser.add_argument(
        '--act-equalization-alpha',
        default=0.5,
        type=float,
        help='If activation equalization is enabled, decide what alpha to use')
    parser.add_argument(
        '--permute-fn',
        choices=['absmax', 'massdiff', 'zigzag', 'random'],
        default=None,
        help=
        'Permutation function to use. If None, no permutation is applied. Works with block rotations when both are enabled.'
    )
    parser.add_argument(
        '--export-target',
        default=None,
        type=lazy_validate_export_target,
        help="Model export. One of 'vllm', 'shark', 'onnx_qcdq', 'sharded_torchmlir_group_weight', "
        "'sharded_packed_torchmlir_group_weight', or 'gguf:<ftype>' (e.g. 'gguf:q4_k_s'; see "
        "brevitas_examples.llm.gguf_export.targets.GGUF_EXPORT_TARGETS for the full list of "
        "supported ftypes). Default: %(default)s")
    parser.add_argument(
        '--export-prefix',
        type=str,
        default=None,
        help=
        "Path prefix to use for the various export flows. If None, a path will be derived from the model name (default: %(default)s)"
    )
    parser.add_argument(
        '--export-path',
        type=str,
        default=None,
        help="Output path for GGUF export. If it ends in '.gguf', treated as the exact file to write "
        "(parent directories created as needed); otherwise treated as a directory to write into "
        "using gguf-py's auto-derived filename. If None, writes to the current working directory. "
        "Default: %(default)s")
    parser.add_argument(
        '--checkpoint-name',
        type=str,
        default=None,
        help="Filename to save checkpoint. If `None`, no checkpoint is saved (default: %(default)s)"
    )
    parser.add_argument(
        '--load-checkpoint',
        action="store_true",
        help='Boolean flag to load_checkpoint, uses checkpoint_name. Default: %(default)s.')
    parser.add_argument(
        '--learned-round',
        default=None,
        choices=[None, 'identity'],
        help='Whether to use learned round. If `None`, RTN is used (default: %(default)s)')
    parser.add_argument(
        '--learned-round-fast-update',
        default=False,
        action="store_true",
        help='Whether to use fast update with learned round. Prototype (default: %(default)s)')
    parser.add_argument(
        '--few-shot-eval',
        type=str,
        default=None,
        choices=['lm_eval', 'lighteval'],
        help='Perform zero_shot evaluation with lm_eval or lighteval. Default: %(default)s.')
    parser.add_argument('--few-shot-override-batch-size', type=int, default=None)
    parser.add_argument(
        '--compile-ptq',
        default=False,
        action="store_true",
        help='Compile for PTQ algorithms. Default: %(default)s.')
    parser.add_argument(
        '--compile-eval',
        default=False,
        action="store_true",
        help='Compile during evaluation. Default: %(default)s.')
    parser.add_argument(
        '--few-shot-zeroshot',
        default=False,
        action="store_true",
        help='Whether to do zero or few shot eval. Default: %(default)s.')
    parser.add_argument(
        '--bos-preprocessing',
        type=str,
        default=None,
        choices=[None, 'document', 'sequence'],
        help=
        'Type of BOS token pre-processing for training and evaluation datasets. Default: %(default)s.'
    )
    parser.add_argument(
        '--few-shot-limit', type=int, default=None, help='Few shot limit. Default: %(default)s.')
    parser.add_argument(
        '--few-shot-tasks',
        default=['arc_challenge', 'arc_easy', 'winogrande', 'piqa'],
        type=str,
        nargs='*',
        help='A list of tasks for zero_shot evaluation. Default: %(default)s')
    parser.add_argument(
        "--awq-scale",
        action="store_true",
        help="Whether to apply AWQ scaling (default: %(default)s).",
    )
    parser.add_argument(
        "--awq-clip",
        action="store_true",
        help="Whether to apply AWQ clipping (default: %(default)s).")

    parser.add_argument(
        '--calibration-batch-size',
        type=int,
        default=1,
        help='Batch size for calibration data loader. (default: %(default)s).')

    # Adds grid optimization (--grid-opt-*) flags. The solver choices are the registered
    # solvers, the GGUF ones included through the import of the GGUF search package above.
    GridOptimizationArgumentParser.add_arguments(parser)

    return parser


def fx_required(args: Namespace):
    _is_required = False
    if args.act_equalization == 'fx':
        _is_required = True
    if args.rotation == 'fx':
        _is_required = True
    if args.quant_sdpa == 'fx':
        _is_required = True
    # Weight equalization requires FX to identify sources and sinks.
    if args.weight_equalization:
        _is_required = True
    # LayerNorm conversion requires FX to identify the source layers that it must update.
    if args.convert_layernorm_to_rmsnorm:
        _is_required = True
    # Affine normalization merging requires FX to identify all sinks.
    # The fused_no_fx and permutation paths create their own FX graphs.
    if args.ln_affine_merge and args.rotation != 'fused_no_fx' and args.permute_fn is None:
        _is_required = True
    return _is_required


def dynamo_required(args: Namespace):
    return fx_required(args) or args.rotation == 'fused_no_fx' or args.permute_fn is not None


def validate(args: Namespace, extra_args: Optional[List[str]] = None) -> None:
    assert args.eval_top_k > 0, 'Error: eval_top_k must be positive.'
    # --optimize-rotations is a deprecated alias for --fine-tune
    if args.optimize_rotations:
        warn(
            "--optimize-rotations is deprecated, use --fine-tune instead.",
            DeprecationWarning,
            stacklevel=2)
        args.fine_tune = True
    if not args.fine_tune:
        assert extra_args is None or len(extra_args) == 0, f"The following unknown arguments were passed: {[extra_arg for extra_arg in extra_args if extra_arg.startswith('--')]}"
    if args.export_target == 'onnx_qcdq':
        try:
            from optimum.exporters.onnx import onnx_export_from_model
        except ImportError as e:
            raise ImportError(
                "ONNX QCDQ export of LLMs requires `optimum`, which is an optional "
                "dependency. Install it with `pip install \"brevitas[llm,export,llm_onnx_export]\"`."
            ) from e
        del onnx_export_from_model
    if args.rotation == 'fx':
        assert args.ln_affine_merge, 'Graph rotation requires to merge LN/RMS norm affine parameters'
        assert args.replace_rmsnorm, 'Graph rotation requires to replace HF RMSNorm with PyTorch ones (torch 2.4+ require)'
        assert args.convert_layernorm_to_rmsnorm, 'Graph rotation requires to replace LayerNorm with RMSNorm'
        # FX is not compatible with few-shot evaluation
        assert args.few_shot_eval is None, "FX is not compatible with few shot evaluation, use fused_no_fx"
    # Otherwise we might end up tracing through dynamo twice and other weird errors.
    # Fused_no_fx takes care of all the rotations-related transformations
    if fx_required(args):
        assert args.rotation != "fused_no_fx", "fused_no_fx is incompatible with any option that requires FX tracing"
    elif args.rotation == 'fused_no_fx':
        assert not args.convert_layernorm_to_rmsnorm, 'LayerNorm is automatically replaced with RMSNorm when running with --rotation=fused_no_fx. Remove the flag --convert-layernorm-to-rmsnorm'
        assert args.replace_rmsnorm, 'Graph rotation requires to replace HF RMSNorm with PyTorch ones (torch 2.4+ require)'
    # Re-validate for callers that build `args` directly without going through argparse (e.g. benchmark sweeps).
    if args.export_target is not None:
        lazy_validate_export_target(args.export_target)
    if not args.no_quantize:
        if args.weight_quant_rescaling_init is not None:
            assert args.weight_quant_rescaling_init > 0, \
                'Error: weight_quant_rescaling_init must be positive.'
        assert (int(args.gptq) + int(args.gpfq) + int(args.qronos)) <= 1, "GPTQ, GPFQ, and/or Qronos are enabled together."
        if (args.gpfq or args.qronos):
            # create_weight_orig=True creates a copy of the weights for the model to use
            # when disabling weight quantization so that any downstream optimization can
            # optimize w.r.t. the original reference model. This is required for GPFQ and
            # Qronos as it would otherwise consistently degrade performance.
            assert not args.disable_create_weight_orig, \
                'Error: create_weight_orig is required with GPFQ and Qronos'
        if args.gpxq_max_accumulator_bit_width is not None:
            assert args.weight_quant_format == 'int', "AXE only supports integer formats."
            assert args.input_quant_format == 'int', "AXE only supports integer formats."
            assert args.input_bit_width is not None, \
                "Specify input bit width; activation quantization is required to guarantee accumulator bounds."
            if not (args.gptq or args.gpfq):
                warn("Max accumulator bit width is specified, but no GPxQ is enabled.")
            if args.gpxq_max_accumulator_tile_size is not None:
                if args.weight_quant_granularity == 'per_group':
                    assert args.gpxq_max_accumulator_tile_size == args.weight_group_size, \
                        "Group size must be equal to tile size with per_group quantization."
                if args.input_quant_granularity == 'per_group':
                    assert args.gpxq_max_accumulator_tile_size == args.input_group_size, \
                        "Group size must be equal to tile size with per_group quantization."

        if args.export_target == 'sharded_torchmlir_group_weight':
            assert args.weight_quant_granularity == 'per_group', "Sharded torch group export requires per group weight quant."
            assert args.input_bit_width is None, "Sharded torch group weight export doesn't support input quant."
            assert not args.quantize_weight_zero_point, "Quantized weight zero point not supported."
        if args.export_target == 'sharded_packed_torchmlir_group_weight':
            assert args.weight_quant_granularity == 'per_group', "Sharded torch group export requires per group weight quant."
            assert args.input_bit_width is None, "Sharded packed torch group weight export doesn't support input quant."
            assert not args.quantize_weight_zero_point, "Quantized weight zero point not supported."
        if args.export_target == 'onnx_qcdq':
            if args.weight_quant_granularity == 'per_group':
                assert args.input_bit_width is None, "ONNX QCDQ per_group quantization requires no input quantization"
            if args.weight_quant_type == 'asym':
                assert args.quantize_weight_zero_point, "Quantized weight zero point required."
            if args.input_bit_width is not None and args.input_quant_type == 'asym':
                assert args.quantize_input_zero_point, "Quantized input zero point required."
        if args.input_bit_width and args.input_scale_type == 'static':
            assert args.act_calibration, "Static input quantization is being applied without activation calibration. Set --act-calibration."

    # Validate grid optimization (--grid-opt-*) flags
    GridOptimizationArgumentParser.validate(args, extra_args)


def attn_quant_format_validator(value):
    if value is None:
        return True
    else:
        return quant_format_validator(value)
