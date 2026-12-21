# Qwen4Exp on H100 through PlatformFL

The vLLM platform plugin selects `PlatformFL` on NVIDIA and other accelerators.
On NVIDIA it inherits vLLM's CudaPlatform and keeps the CUDA enum, native
attention selection and graph wrapper. The default NvidiaWorkerFL initializes
FL dispatch and FlagGems on top of the upstream GPU worker.

## Tested environment

The plugin does not pin vLLM. Use a build that provides the Qwen4Exp
model, kernels and cache helpers used by this example. The container
script reuses an installed vLLM. Run the smoke test after upgrades.

The H100 run used vLLM 0.35.0, Torch 2.14 CUDA 13.0 and upstream
Triton 3.8.0. The following source checkouts are installed in the test
environment under /workspace.

* FlagGems at `6fe7709e7717`
* FlagGems-vllm at `80a8e9716abe`
* FlagCX at `c93438decaba`, built with `make -j10 USE_NVIDIA=1 CCL_HOME=/workspace/nccl`
  against the installed NCCL headers and library.

From the plugin checkout in the prepared container, run

```bash
source /workspace/fl-env/bin/activate
export USE_FLAGGEMS=1 VLLM_FL_PREFER=flagos FLAGCX_PATH=/workspace/FlagCX
export LD_LIBRARY_PATH="$FLAGCX_PATH/build/lib:/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
python examples/qwen4_native_smoke.py
# In a container with two visible GPUs
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/qwen4_native_smoke.py
```

Use `python -m vllm.entrypoints.cli.main` through this interpreter. For TP,
Torch uses NCCL process groups. With FLAGCX_PATH set, FL routes device
reductions through the FlagCX C API and disables competing custom reductions.
Without that variable CUDA uses the upstream communicator.

With Triton 3.8 on NVIDIA the default FlagGems ATen replacements are limited
to embedding, ones, zeros and cat because the pinned pointwise generator
uses an incompatible block pointer API. Explicit whitelists override this
selection. FL model operators are selected separately through OpManager.

The factory binds components by name alone. QSA can use a platform-provided
class for a different cache layout. PLE uses the platform's metadata alignment
requirement. The five HC and PLE custom ops resolve through OpManager, which
provides upstream vLLM kernels and optional FlagGems implementations. The
optimized path retains its input-shape checks.

`SharedBuffer` exposes the backbone's scratch tensor only to its QSA layers.
These sequential layers reuse packed int32 top-k rows, not KV cache contents. The draft predictor
initially allocates separate storage for upstream rebinding. Both paths use the
upstream width calculation, including the valid-count column. A missing or
incompatible buffer fails at construction. Non-indexed layers need no buffer.

The architecture suite covers backend selection, registration scope, buffer
contracts and CUDA iHC combine numerics. The targeted routing tests run without
the repository-wide multi-vendor fixtures. Neither suite requires checkpoint
weights or measures end-to-end serving performance.

## Inference checks

The smoke test uses synthetic BF16 weights in eager mode, one linear layer
and two QSA layers with a shared CUDA top-k tensor. It checks PlatformFL,
the worker, FL model registration, the selected HC provider and calls to
the FlagGems HC kernel during generation. With two ranks it also requires
actual FlagCX all-reduce calls. Each of two prompts generates three tokens.
This checks execution and token bounds only. It does not measure accuracy
on a checkpoint, MTP decoding or performance.

## QSA, GDN and MoE dispatch

The factory lazily registers GDN and the standard fused router through
vLLM's `PluggableLayer.register_oot`. It also registers a `CustomOp` for
`ChunkGatedDeltaRule`. The factory constructs the upstream GDN class and
vLLM instantiates the registered subclass. Repeated layer construction
preserves existing registrations, including those of device plugins.

These registrations are process-wide. GDN checks the Qwen4Exp text config
and the FL MoE block opts its router into managed softmax. Other models
keep upstream execution. The router retains its original initialization
and routing state. TritonExperts still uses the quantization method's
`experts_cls` slot for reduction.

The QSA indexer is a plain PyTorch module with no matching registration
hook. FL keeps the upstream attention owner and adapts the indexer locally.
A platform can still supply a QSA class for a different cache layout.

All twelve managed calls enter through `models/qwen4_exp/ops.py`.
`OpManager.call_once` caches the policy order and checks provider support
against the current inputs before every launch. Missing optional kernels,
unsupported layouts, padding masks and expert maps can change the selection.
If no allowed provider supports the inputs, the call fails before a cache or
state write. A kernel error propagates without a second launch.

`get_selected_impl_id(name)` reports the policy preference. Pass the operator
arguments as well to preview the input-specific choice. Dispatch logs record
the selected implementation when it changes.

Fused GDN prefill and speculative batches use upstream orchestration.
The Triton/FLA chunk operator can still enter OpManager from upstream.
For packed BF16 prefill the FlagGems adapter transposes the recurrent
state between vLLM's [V, K] and FlagGems' [K, V] layouts. It uses fresh
sequence offsets because the scheduler can update a buffer in place.
Graph capture, unsupported inputs and explicit output buffers retain the
native path when allowed. FlashInfer and other specialized prefill paths,
QSA sparse attention, decode recurrence and expert GEMMs remain upstream.

| OpManager key | FlagGems path | Upstream path |
| --- | --- | --- |
| `fl_qwen4_qsa_prepare` | Fused BF16 preparation without caching step tensors | FP8 main cache |
| `fl_qwen4_qsa_store_cache_rows` | Standalone BF16 indexer writes | Other cache types |
| `fl_qwen4_chunk_gated_delta_rule` | Packed BF16, matching head counts and 128-wide heads | Other FLA inputs |
| `fl_qwen4_causal_conv1d_fn` | Standalone BF16 prefill | Existing fused prefill |
| `fl_qwen4_causal_conv1d_update` | BF16 single-step updates | Speculation, explicit output buffers |
| `topk_softmax` | Dense, unmasked routing with at most 32 selections and 1024 experts | Masked routing |
| `moe_sum` | Ordinary Triton expert reduction | Expert maps |

The same preference applies to the five iHC and PLE keys
(`fl_qwen4_grouped_norm`, `fl_qwen4_hc_gate_mix`, `fl_qwen4_hc_combine`,
`fl_qwen4_hc_combine_norm`, `fl_qwen4_ple_gate`). Use `op_backends` or
`VLLM_FL_PER_OP` to override individual keys, for example
`VLLM_FL_PER_OP='moe_sum=vendor|flagos'`.

The smoke test checks that the original five vLLM function objects survive
model construction and generation. The unfused case uses width-three
convolution, chunked prefill and unmasked routing. The native checks require
CUDA selection through OpManager and zero calls to the monitored FlagGems
implementations.

```bash
python examples/qwen4_native_smoke.py --unfused
python examples/qwen4_native_smoke.py --native
python examples/qwen4_native_smoke.py --native --unfused
```
