# LLM quantization

## Requirements

The requirements can be installed as followed:

```bash
pip install -e .[export,llm]
```

## Run

For reproducible GGUF solver comparisons, including GGUF recipe
baselines and coverage caveats, see [solver experiments](benchmark/experiments/README.md).

Set the env variable `BREVITAS_JIT=1` to speed up the quantization process. Currently unsupported whenever export is also toggled or with MSE based scales/zero-points.

When using `--optimize-rotations`, the rotation training procedure relies on the Trainer class (https://huggingface.co/docs/transformers/en/main_classes/trainer). Therefore, training can be further configured by passing arguments accepted by the dataclass TrainingArguments (https://huggingface.co/docs/transformers/en/main_classes/trainer#transformers.TrainingArguments), e.g. `--learning_rate`, `--weight_decay`, `per_device_train_batch_size`.

```bash
usage: main.py [-h] [--config CONFIG] [--model MODEL] [--custom-quantizer CUSTOM_QUANTIZER] [--dtype {auto,float32,float16,bfloat16}] [--seed SEED] [--nsamples NSAMPLES]
               [--nsamples-rot-calibration NSAMPLES_ROT_CALIBRATION] [--seqlen SEQLEN] [--eval] [--eval-top-k EVAL_TOP_K] [--dataset {wikitext2,c4,pile,fineweb,tulu3_sft}] [--dataset-eval-split {validation,test}]
               [--gpxq-block-name GPXQ_BLOCK_NAME] [--gpxq-buffer-device {cpu,same}] [--weight-bit-width WEIGHT_BIT_WIDTH] [--weight-param-method {stats,mse,hqo}]
               [--weight-scale-precision {signed_float_scale,float_scale,po2_scale}] [--weight-quant-rescaling-init WEIGHT_QUANT_RESCALING_INIT] [--weight-narrow-range] [--weight-quant-type {sym,asym}]
               [--weight-quant-format WEIGHT_QUANT_FORMAT] [--weight-quant-granularity {per_channel,per_tensor,per_group}] [--scale-rounding-func-type {round,ceil,floor,midmax}]
               [--weight-group-dim {1,0}] [--weight-group-size WEIGHT_GROUP_SIZE] [--quantize-weight-zero-point] [--input-bit-width INPUT_BIT_WIDTH] [--input-quant-format INPUT_QUANT_FORMAT]
               [--input-param-method {stats,mse}] [--input-scale-precision {signed_float_scale,float_scale,po2_scale}] [--input-scale-type {static,dynamic,no_scale}] [--input-quant-type {sym,asym}]
               [--input-narrow-range] [--input-quant-granularity {per_tensor,per_row,per_group}] [--input-group-size INPUT_GROUP_SIZE] [--attn-quant-config {qkvs,qkv,kv}]
               [--attn-bit-width ATTN_BIT_WIDTH] [--attn-quant-format ATTN_QUANT_FORMAT] [--attn-param-method {stats,mse}] [--attn-scale-precision {signed_float_scale,float_scale,po2_scale}]
               [--attn-scale-type {static,dynamic,no_scale}] [--attn-quant-type {sym,asym}] [--attn-quant-granularity {per_tensor,per_row,per_group}] [--attn-group-size ATTN_GROUP_SIZE]
               [--learned-round-lr LEARNED_ROUND_LR] [--learned-round-scale-lr LEARNED_ROUND_SCALE_LR] [--learned-round-scale-momentum LEARNED_ROUND_SCALE_MOMENTUM]
               [--learned-round-iters LEARNED_ROUND_ITERS] [--learned-round-scale] [--quantize-input-zero-point] [--quantize-first-last-layer] [--magr] [--magr-alpha MAGR_ALPHA] [--qronos]
               [--qronos-alpha QRONOS_ALPHA] [--grid-opt-magnitude {one,square,abs,sqrt_abs,rms_quad,rms_plus_abs}] [--grid-opt-magnitude-factor GRID_OPT_MAGNITUDE_FACTOR]
               [--grid-opt-magnitude-scope {block,shared_step,row}] [--grid-opt-sweep-steps GRID_OPT_SWEEP_STEPS] [--grid-opt-sweep-step GRID_OPT_SWEEP_STEP]
               [--grid-opt-scale-placement {absmax,sweep}] [--gptq] [--gpfq] [--gpxq-act-order] [--gpxq-use-quant-activations] [--gpxq-use-grid-optimization] [--disable-create-weight-orig]
               [--gpxq-max-accumulator-bit-width GPXQ_MAX_ACCUMULATOR_BIT_WIDTH] [--gpxq-max-accumulator-tile-size GPXQ_MAX_ACCUMULATOR_TILE_SIZE] [--act-calibration] [--grid-optimization] [--bias-corr] [--ln-affine-merge]
               [--convert-layernorm-to-rmsnorm] [--replace-rmsnorm] [--no-quantize] [--scaling-min-val SCALING_MIN_VAL] [--quant-sdpa {eager,functional,fx}]
               [--eager-quant-sdpa-class EAGER_QUANT_SDPA_CLASS] [--weight-equalization] [--rotation {fx,layerwise,fused_no_fx}] [--fine-tune] [--optimize-rotations] [--custom-trainer CUSTOM_TRAINER]
               [--rotation-mode {had,ort}] [--rotation-orphan-sink] [--rotation-sdpa-regions] [--rotation-layers-to-expand [ROTATION_LAYERS_TO_EXPAND ...]] [--expansion-step EXPANSION_STEP]
               [--rotation-block-size ROTATION_BLOCK_SIZE] [--disable-block-rotation-for-fused] [--svd-quant] [--svd-quant-rank SVD_QUANT_RANK] [--svd-quant-iters SVD_QUANT_ITERS]
               [--act-equalization {None,layerwise,fx}] [--act-equalization-alpha ACT_EQUALIZATION_ALPHA] [--permute-fn {absmax,massdiff,zigzag,random}] [--export-target EXPORT_TARGET]
               [--export-prefix EXPORT_PREFIX] [--export-path EXPORT_PATH] [--checkpoint-name CHECKPOINT_NAME] [--load-checkpoint] [--learned-round {None,identity}] [--learned-round-fast-update]
               [--few-shot-eval {lm_eval,lighteval}] [--few-shot-override-batch-size FEW_SHOT_OVERRIDE_BATCH_SIZE] [--compile-ptq] [--compile-eval] [--few-shot-zeroshot]
               [--bos-preprocessing {None,document,sequence}] [--few-shot-limit FEW_SHOT_LIMIT] [--few-shot-tasks [FEW_SHOT_TASKS ...]] [--awq-scale] [--awq-clip]
               [--calibration-batch-size CALIBRATION_BATCH_SIZE] [--grid-opt-solver {chunked-piso,gguf-descent,gguf-minmax,gguf-sweep,piso}]
               [--grid-opt-use-quant-activations | --no-grid-opt-use-quant-activations] [--grid-opt-solver-batch-size GRID_OPT_SOLVER_BATCH_SIZE] [--grid-opt-objective {unquantized,quantized,mismatched}]
               [--grid-opt-group-sequential | --no-grid-opt-group-sequential] [--grid-opt-group-sequential-act-order | --no-grid-opt-group-sequential-act-order] [--grid-opt-covariance-mode {dense,diagonal,identity}]
               [--grid-opt-group-gpxq-layer-interleaved | --no-grid-opt-group-gpxq-layer-interleaved]

LLM quantization

options:
  -h, --help            show this help message and exit
  --config CONFIG       Specify alternative default commandline args (e.g., config/default_template.yml). Default: None.
  --model MODEL         HF model name. Default: facebook/opt-125m.
  --custom-quantizer CUSTOM_QUANTIZER
                        Override the quantization list and/or post-process the quantized model with a user-defined quantization plugin. The plugin can be a registered name or a .py file path followed by
                        :plugin_name. Default: None.
  --dtype {auto,float32,float16,bfloat16}
                        Data type for model. Default: auto
  --seed SEED           Seed for sampling the calibration data. Default: 0.
  --nsamples NSAMPLES   Number of calibration data samples. Set to -1 to load the entire dataset. Default: 128.
  --nsamples-rot-calibration NSAMPLES_ROT_CALIBRATION
                        Number of calibration data samples for rotation. Default: 800.
  --seqlen SEQLEN       Sequence length. Default: 2048.
  --eval                Eval model PPL, EAR, and KLD on the chosen dataset.
  --eval-top-k EVAL_TOP_K
                        Number of tokens to evaluate EAR and KLD on. Default: 10.
  --dataset {wikitext2,c4,pile,fineweb,tulu3_sft}
                        Dataset to use for quantization (default: wikitext2)
  --dataset-eval-split {validation,test}
                        Specify which split to use for the evaluation dataset (default: validation)
  --gpxq-block-name GPXQ_BLOCK_NAME, --block-name GPXQ_BLOCK_NAME
                        Attribute for model blocks. Used for faster GPxQ optimization (if FX is not needed) and learned round (default: None)
  --gpxq-buffer-device {cpu,same}
                        Device for GPxQ buffers. "same" means using the same device for the buffer as the layer weights. Default: cpu.
  --weight-bit-width WEIGHT_BIT_WIDTH
                        Weight bit width. Default: 8.
  --weight-param-method {stats,mse,hqo}
                        How scales/zero-point are determined. Default: stats.
  --weight-scale-precision {signed_float_scale,float_scale,po2_scale}
                        Whether scale is a float value or a po2. Default: float_scale.
  --weight-quant-rescaling-init WEIGHT_QUANT_RESCALING_INIT
                        Value to rescale weight quantization grid, None -> no rescaling. Default: None.
  --weight-narrow-range
                        Use narrow range for weight quantization. Default: False.
  --weight-quant-type {sym,asym}
                        Weight quantization type. Default: sym.
  --weight-quant-format WEIGHT_QUANT_FORMAT
                        Weight quantization type. Either int or eXmY, with X+Y==weight_bit_width-1. It's possible to add float_ocp_ or float_fnuz_ before the exponent/mantissa bitwidth. Default: int.
  --weight-quant-granularity {per_channel,per_tensor,per_group}
                        Granularity for scales/zero-point of weights. Default: per_group.
  --scale-rounding-func-type {round,ceil,floor,midmax}
                        Rounding function to use with Po2 scale. Default: None.
  --weight-group-dim {1,0}
                        Override default group_dim for groupsize quantization, None -> layer-dependent. Default: None.
  --weight-group-size WEIGHT_GROUP_SIZE
                        Group size for per_group weight quantization. Default: 128.
  --quantize-weight-zero-point
                        Quantize weight zero-point.
  --input-bit-width INPUT_BIT_WIDTH
                        Input bit width, None -> disables input quantization. Default: None.
  --input-quant-format INPUT_QUANT_FORMAT
                        Input quantization type. Either int or eXmY, with X+Y==weight_bit_width-1. It's possible to add float_ocp_ or float_fnuz_ before the exponent/mantissa bitwidth. Default: int.
  --input-param-method {stats,mse}
                        How scales/zero-point are determined. stats: percentile for static, absmax or minmax for dynamic. mse: grid-search the clipping range that minimises the quantization MSE, starting
                        from absmax (sym) or minmax (asym); static int only. Default: stats.
  --input-scale-precision {signed_float_scale,float_scale,po2_scale}
                        Whether input scale is a float value or a po2. Default: float_scale.
  --input-scale-type {static,dynamic,no_scale}
                        Whether input scale is a static value or a dynamic value.
  --input-quant-type {sym,asym}
                        Input quantization type. Default: asym.
  --input-narrow-range  Use narrow range for input quantization. Default: False.
  --input-quant-granularity {per_tensor,per_row,per_group}
                        Granularity for scales/zero-point of inputs. Default: per_tensor.
  --input-group-size INPUT_GROUP_SIZE
                        Group size for per_group input quantization. Default: 64.
  --attn-quant-config {qkvs,qkv,kv}
                        Decide which parts of attention should be quantized. "kv" will only quantize KV, "qkvs" will quantize all MatMuls in attention (QKV & Softmax output). Note: --quant-sdpa needs be
                        set for this to have an effect. Default: qkvs
  --attn-bit-width ATTN_BIT_WIDTH
                        Attention bit width, None -> same as input. Default: None.
  --attn-quant-format ATTN_QUANT_FORMAT
                        Attention quantization type. Either int or eXmY, with X+Y==weight_bit_width-1. It's possible to add float_ocp_ or float_fnuz_ before the exponent/mantissa bitwidth. None -> same
                        as input. Default: None.
  --attn-param-method {stats,mse}
                        How scales/zero-point are determined, None -> same as input. Default: None.
  --attn-scale-precision {signed_float_scale,float_scale,po2_scale}
                        Whether input scale is a float value or a po2, None -> same as input. Default: None.
  --attn-scale-type {static,dynamic,no_scale}
                        Whether input scale is a static value or a dynamic value, None -> same as input. Default: None.
  --attn-quant-type {sym,asym}
                        Input quantization type, None -> same as input. Default: None.
  --attn-quant-granularity {per_tensor,per_row,per_group}
                        Granularity for scales/zero-point of inputs, None -> same as input. Default: None.
  --attn-group-size ATTN_GROUP_SIZE
                        Group size for per_group input quantization, None -> same as input. Default: None.
  --learned-round-lr LEARNED_ROUND_LR
                        Learning rate for learned round parameter optimization. Default: 0.005
  --learned-round-scale-lr LEARNED_ROUND_SCALE_LR
                        Learning rate for scale optimization during round learning. Default: 0.01
  --learned-round-scale-momentum LEARNED_ROUND_SCALE_MOMENTUM
                        Learning rate for scale optimization during round learning. Default: 0.9
  --learned-round-iters LEARNED_ROUND_ITERS
                        Number of iterations for learned round. Default: 200.
  --learned-round-scale
                        Learned scale factor together with round.
  --quantize-input-zero-point
                        Quantize input zero-point.
  --quantize-first-last-layer
                        Quantize the first (embedding) and last nn.Linear layer. When not set, the embedding is left unquantized and the last layer weight quantizer is forced to None, overriding any
                        definition from a custom quantizer.
  --magr                Apply MagR.
  --magr-alpha MAGR_ALPHA
                        Alpha for MagR. Default: 0.01.
  --qronos              Apply Qronos.
  --qronos-alpha QRONOS_ALPHA
                        Alpha for Qronos. Default: 1e-06.
  --grid-opt-magnitude {one,square,abs,sqrt_abs,rms_quad,rms_plus_abs}
                        GGUF solvers: the per-weight term the fit is weighed by, on top of the importance of its input channel. rms_quad is sqrt(factor * mean(w^2) + w^2), with the mean over --grid-
                        opt-magnitude-scope. Default: rms_quad.
  --grid-opt-magnitude-factor GRID_OPT_MAGNITUDE_FACTOR
                        GGUF solvers: the factor of --grid-opt-magnitude rms_quad. Default: 1.0.
  --grid-opt-magnitude-scope {block,shared_step,row}
                        GGUF solvers: what the mean square of --grid-opt-magnitude is taken over. shared_step, the groups sharing a scale step, requires a quantizer whose scales are quantized on a grid
                        of their own. Default: row.
  --grid-opt-sweep-steps GRID_OPT_SWEEP_STEPS
                        GGUF solvers: number of trial scales of a sweep. Default: the solver's own, 9 on each side of the absmax scale without a zero-point, 36 with one.
  --grid-opt-sweep-step GRID_OPT_SWEEP_STEP
                        GGUF solvers: spacing of the trial scales of a sweep. Default: the solver's own, 0.1 without a zero-point, 0.05 with one.
  --grid-opt-scale-placement {absmax,sweep}
                        GGUF solvers, for a quantizer whose scales are stored on a grid of their own: place them there by their largest magnitude (absmax) or by a weighted sweep around it (sweep).
                        Default: sweep.
  --gptq                Apply GPTQ.
  --gpfq                Apply GPFQ.
  --gpxq-act-order      Apply GPxQ activation ordering.
  --gpxq-use-quant-activations
                        Use quantized activations in GPxQ.
  --gpxq-use-grid-optimization
                        Use grid optimization with GPTQ or Qronos.
  --disable-create-weight-orig
                        Disable maintaining original weights for non-quant forward pass. Default: False.
  --gpxq-max-accumulator-bit-width GPXQ_MAX_ACCUMULATOR_BIT_WIDTH
                        Maximum accumulator bit width for GPxQ using AXE.
  --gpxq-max-accumulator-tile-size GPXQ_MAX_ACCUMULATOR_TILE_SIZE
                        Maximum accumulator tile size for GPxQ using AXE.
  --act-calibration     Apply activation calibration.
  --grid-optimization   Optimize the weight quantization grids on the calibration data (see --grid-opt-*).
  --bias-corr           Apply bias correction.
  --ln-affine-merge     Merge LN affine params.
  --convert-layernorm-to-rmsnorm
                        Merge LN affine params.
  --replace-rmsnorm     Replace HF RMSNorms with Torch one.
  --no-quantize         Disable quantization.
  --scaling-min-val SCALING_MIN_VAL
                        Minimum value to clamp scale to when using bf16 or fp16 quantization.
  --quant-sdpa {eager,functional,fx}
                        Define how to quantize SDPA. (default: None)
  --eager-quant-sdpa-class EAGER_QUANT_SDPA_CLASS
                        If quant_sdpa is eager, specify the name of the attention class. (default: auto)
  --weight-equalization
                        Apply weight equalization. Relevant to ReLU based models (e.g. OPT).
  --rotation {fx,layerwise,fused_no_fx}
                        Apply graph rotation equalization
  --fine-tune           Enable the training / fine-tuning pipeline. When used with --rotation, rotation matrices are parametrized and optimized. When used without --rotation, a custom trainer plugin can
                        fine-tune all model weights (default: False).
  --optimize-rotations  Deprecated: use --fine-tune instead. Implies --fine-tune (default: False).
  --custom-trainer CUSTOM_TRAINER
                        Path to a custom training plugin, in the format "path/to/plugin.py:config_name". The plugin .py file should register a custom Trainer class into the TRAINER_REGISTRY. The Trainer
                        class may expose a "training_args_cls" class attribute to customise the training arguments (including the optimizer setup via "optimizer_scheduler_args"); otherwise the LLM
                        example defaults are used. Implies --fine-tune. Default: None.
  --rotation-mode {had,ort}
                        If GraphRotation is enabled, decide how to compute the random rotation matrix that is fully fused. Online or partial rotation will always be Hadamard
  --rotation-orphan-sink
                        If GraphRotation is enabled, decide wheter to add standalone hadamard matrices for the unfused layers
  --rotation-sdpa-regions
                        If GraphRotation is enabled, decide wheter to equalize across SDPA
  --rotation-layers-to-expand [ROTATION_LAYERS_TO_EXPAND ...]
                        A list of module names to expand with hadamard rotation. Default: []
  --expansion-step EXPANSION_STEP
                        When layer expansion is set, decide how much to increase the layer sizes. Default: 1
  --rotation-block-size ROTATION_BLOCK_SIZE
                        Perform blockwise rotations when possible. Default: None
  --disable-block-rotation-for-fused
                        Disable block rotations when using fused rotations. Default: False
  --svd-quant           Apply SVDQuant.
  --svd-quant-rank SVD_QUANT_RANK
                        Rank to use for SVDQuant (default: 32).
  --svd-quant-iters SVD_QUANT_ITERS
                        Number of iterations to use for SVDQuant (default: 1).
  --act-equalization {None,layerwise,fx}
                        Apply activation equalization (SmoothQuant). Layerwise introduces standalone mul nodes,while fx merges them whenever possible into previous tensors, which is possible on ReLU
                        based models (e.g. OPT).
  --act-equalization-alpha ACT_EQUALIZATION_ALPHA
                        If activation equalization is enabled, decide what alpha to use
  --permute-fn {absmax,massdiff,zigzag,random}
                        Permutation function to use. If None, no permutation is applied. Works with block rotations when both are enabled.
  --export-target EXPORT_TARGET
                        Model export. One of 'vllm', 'shark', 'onnx_qcdq', 'sharded_torchmlir_group_weight', 'sharded_packed_torchmlir_group_weight', or 'gguf:<ftype>' (e.g. 'gguf:q4_k_s'; see
                        brevitas_examples.llm.gguf_export.targets.GGUF_EXPORT_TARGETS for the full list of supported ftypes). Default: None
  --export-prefix EXPORT_PREFIX
                        Path prefix to use for the various export flows. If None, a path will be derived from the model name (default: None)
  --export-path EXPORT_PATH
                        Output path for GGUF export. If it ends in '.gguf', treated as the exact file to write (parent directories created as needed); otherwise treated as a directory to write into using
                        gguf-py's auto-derived filename. If None, writes to the current working directory. Default: None
  --checkpoint-name CHECKPOINT_NAME
                        Filename to save checkpoint. If `None`, no checkpoint is saved (default: None)
  --load-checkpoint     Boolean flag to load_checkpoint, uses checkpoint_name. Default: False.
  --learned-round {None,identity}
                        Whether to use learned round. If `None`, RTN is used (default: None)
  --learned-round-fast-update
                        Whether to use fast update with learned round. Prototype (default: False)
  --few-shot-eval {lm_eval,lighteval}
                        Perform zero_shot evaluation with lm_eval or lighteval. Default: None.
  --few-shot-override-batch-size FEW_SHOT_OVERRIDE_BATCH_SIZE
  --compile-ptq         Compile for PTQ algorithms. Default: False.
  --compile-eval        Compile during evaluation. Default: False.
  --few-shot-zeroshot   Whether to do zero or few shot eval. Default: False.
  --bos-preprocessing {None,document,sequence}
                        Type of BOS token pre-processing for training and evaluation datasets. Default: None.
  --few-shot-limit FEW_SHOT_LIMIT
                        Few shot limit. Default: None.
  --few-shot-tasks [FEW_SHOT_TASKS ...]
                        A list of tasks for zero_shot evaluation. Default: ['arc_challenge', 'arc_easy', 'winogrande', 'piqa']
  --awq-scale           Whether to apply AWQ scaling (default: False).
  --awq-clip            Whether to apply AWQ clipping (default: False).
  --calibration-batch-size CALIBRATION_BATCH_SIZE
                        Batch size for calibration data loader. (default: 1).
  --grid-opt-solver {chunked-piso,gguf-descent,gguf-minmax,gguf-sweep,piso}
                        Solver that optimizes the scale. piso is PiSO (Piecewise Scale Optimization); chunked-piso is a faster variant that only supports positive scales; the gguf-* solvers are
                        GGUF-style block scale searches. Default: piso
  --grid-opt-use-quant-activations
                        Enable Use quantized activations with --grid-optimization. Default: enabled
  --no-grid-opt-use-quant-activations
                        Disable Use quantized activations with --grid-optimization. Default: enabled
  --grid-opt-solver-batch-size GRID_OPT_SOLVER_BATCH_SIZE
                        The number of weight rows/channels in a given layer for which the scale is optimized in parallel. When set to None all the scales in the layer are optimized at the same time
                        (fastest but more memory required).
  --grid-opt-objective {unquantized,quantized,mismatched}
                        Reconstruction objective of --grid-optimization, ||X w - s X_tilde q(w)||^2, where X_tilde are the activations the layer sees. unquantized: X_tilde = X, with the previous layers
                        left unquantized. quantized: X_tilde = X, from the quantized previous layers. mismatched: X_tilde from the quantized previous layers, X from the float model. With --gpxq-use-
                        grid-optimization the objective follows the error-correction algorithm (GPTQ: quantized, Qronos: mismatched). Default: unquantized
  --grid-opt-group-sequential
                        Enable With per-group weights and --grid-opt-covariance-mode dense, optimize the groups one at a time, each against the reconstruction of the groups before it. Otherwise,
                        every group is optimized independently. Not supported with group-interleaved --gpxq-use-grid-optimization. Default: disabled
  --no-grid-opt-group-sequential
                        Disable With per-group weights and --grid-opt-covariance-mode dense, optimize the groups one at a time, each against the reconstruction of the groups before it. Otherwise,
                        every group is optimized independently. Not supported with group-interleaved --gpxq-use-grid-optimization. Default: disabled
  --grid-opt-group-sequential-act-order
                        Enable With --grid-opt-group-sequential and --grid-optimization, process groups by descending sum of diag(H) (most important first) instead of natural order. Ignored with --gpxq-
                        use-grid-optimization, where the column order is controlled by --gpxq-act-order. Default: enabled
  --no-grid-opt-group-sequential-act-order
                        Disable With --grid-opt-group-sequential and --grid-optimization, process groups by descending sum of diag(H) (most important first) instead of natural order. Ignored with --gpxq-
                        use-grid-optimization, where the column order is controlled by --gpxq-act-order. Default: enabled
  --grid-opt-covariance-mode {dense,diagonal,identity}
                        How the solver uses the covariance matrices H and G. dense: the full matrices accumulated from the calibration data, for a solver that supports them (none of the current
                        ones does); each group keeps the block of its own weights. diagonal: only diag(H) (and diag(G)), discarding cross-weight interactions. identity: ignore the calibration data
                        entirely and use H=I, G=None (pure weight MSE); the calibration forward passes still run. Default: diagonal
  --grid-opt-group-gpxq-layer-interleaved
                        Enable Selects how the solver is interleaved with GPxQ for group-wise weight quantization (paper: interleaved integration strategies). When enabled, all group scales are optimized
                        once per layer (layer-interleaved). When disabled (default), each group scale is optimized at its boundary during GPxQ (group-interleaved). Only applies with --gpxq-use-grid-
                        optimization and per-group weights; per-channel quantization is always layer-interleaved regardless. Default: disabled
  --no-grid-opt-group-gpxq-layer-interleaved
                        Disable Selects how the solver is interleaved with GPxQ for group-wise weight quantization (paper: interleaved integration strategies). When enabled, all group scales are
                        optimized once per layer (layer-interleaved). When disabled (default), each group scale is optimized at its boundary during GPxQ (group-interleaved). Only applies with --gpxq-
                        use-grid-optimization and per-group weights; per-channel quantization is always layer-interleaved regardless. Default: disabled
```
