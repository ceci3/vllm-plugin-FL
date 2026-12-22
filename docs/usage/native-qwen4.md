# Qwen4Exp on H100 through PlatformFL

The vLLM platform plugin selects `PlatformFL` on NVIDIA and other accelerators.
On NVIDIA it inherits vLLM's CudaPlatform and keeps the CUDA enum, native
attention selection and graph wrapper. The default NativeWorkerFL initializes
FL dispatch and FlagGems on top of the upstream GPU worker.

The hardware adapter chooses the platform base before class construction.
Compatible devices inherit upstream device initialization, model loading and
runner selection. Explicit worker choices are preserved on this path. Devices
requiring FL-specific runners still use the legacy adapter. The native path
uses public module hooks for IO dumps and preserves inference mode, so
composite operations may appear without their constituent leaf operations.
It does not rewrite QSA kernels or patch MiniCPM-O processing classes.

For mixed dispatch, set `USE_FLAGGEMS=1 VLLM_FL_PREFER=vendor` and
`VLLM_FL_PER_OP='fl_ihc_gate_mix=flagos|vendor'`. Preference orders available
providers. Explicit disables and allow/deny lists still restrict registration.

## Worker and runner selection

With an automatic worker, PlatformFL first lets the platform choose its worker.
If vLLM selects its GPU Worker, NativeWorkerFL inherits its device setup and
runner factory. Other platforms can require their own device setup. Their FL
worker uses `hardware/worker.py` to select the upstream GPUModelRunner when
compatible. Iluvatar shares this execution loop and supplies its own pipeline
transport. Ascend extends the runner for KV storage and graph capture and
adapts attention metadata through model state. Devices requiring the legacy
runner still need the V1 graph capture API.

The runner path does not replace upstream sampling functions or rewrite
Triton sources. Older device stacks that depended on those changes need
compatible native kernels. AMD, T-Head, Iluvatar and Ascend currently report
pinned memory as unavailable to avoid unsupported mapped host buffers. This
can also affect host transfer performance.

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

## Shared component dispatch

FL workers call `register_components()` before model construction. vLLM
resolves `QwenGatedDeltaNetAttention`, `FusedTopKRouter` and `RoutedExperts`
through `PluggableLayer.register_oot`, and `ChunkGatedDeltaRule` through
`CustomOp.register_oot`. Registrations apply to all models using those
classes in the worker process. Existing device registrations take priority.

Each model keeps its own upstream MoE block. The shared router handles
softmax and delegates other scoring functions to vLLM. The routed experts
select the FL reduction only when the quantization method uses the standard
`TritonExperts` class. Other expert implementations keep their own reduction.

The QSA indexer is a plain PyTorch module with no matching registration
hook. FL keeps the upstream attention owner and adapts the indexer locally.
A platform can still supply a QSA class for a different cache layout.

All five component families use `vllm_fl/components/ops.py`. Models with
compatible tensor and cache layouts can import `QSAFL`, `GatedResidual` and
`PLELayerFL` from `vllm_fl.components.qsa`, `.ihc` and `.ple` respectively.
They inherit the upstream classes provided in vLLM's Qwen4Exp package.
The model chooses the layers, creates their configuration and owns the
shared QSA index buffer and PLE token history. No global registration of
these three layer classes is needed.

`OpManager.call_once` caches the policy order and checks provider support
against the current inputs before every launch. Missing optional kernels,
unsupported layouts, padding masks and expert maps can change the selection.
If no allowed provider supports the inputs, the call fails before a cache or
state write. A kernel error propagates without a second launch.

`get_selected_impl_id(name)` reports the policy preference. Pass the operator
arguments as well to preview the input-specific choice. Dispatch logs record
the selected implementation when it changes.

Each backend registers its own functions and input checks. CUDA and
reference share vLLM calls in `dispatch/backends/upstream.py`. FlagGems
adapters use the public `flaggems_vllm` exports, including device-specific
overrides. The iHC and PLE eligibility checks are internal. QSA preparation
uses the uncached kernel because the public launcher retains step tensors.
If that kernel is absent, OpManager excludes it before dispatch.

Interleaved GDN projections can produce gate tensors with a strided head
axis. FL makes them contiguous only when needed by the kernel layout.
For mixed batches, the Triton prefill result is copied into the caller's
prefill slice so the preceding decode rows stay intact. FlashInfer already
writes into the supplied buffer.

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
| `fl_qsa_prepare` | Fused BF16 preparation without caching step tensors | FP8 main cache |
| `fl_qsa_store_cache_rows` | Standalone BF16 indexer writes | Other cache types |
| `fl_gdn_chunk_gated_delta_rule` | Packed BF16, matching head counts and 128-wide heads | Other FLA inputs |
| `fl_gdn_causal_conv1d_fn` | Standalone BF16 prefill | Existing fused prefill |
| `fl_gdn_causal_conv1d_update` | BF16 single-step updates | Speculation, explicit output buffers |
| `topk_softmax` | Dense, unmasked routing with at most 32 selections and 1024 experts | Masked routing |
| `moe_sum` | Ordinary Triton expert reduction | Expert maps |

The same preference applies to the five iHC and PLE keys
(`fl_ihc_grouped_norm`, `fl_ihc_gate_mix`, `fl_ihc_combine`,
`fl_ihc_combine_norm`, `fl_ple_gate`). Use `op_backends` or
`VLLM_FL_PER_OP` to override individual keys, for example
`VLLM_FL_PER_OP='moe_sum=vendor|flagos'`.

Legacy `fl_qwen4_` policy keys are translated on input only. New keys take
precedence and apply across models. The component provider IDs are
`flagos.gdn`, `flagos.qsa`, `flagos.ihc` and `flagos.ple`. For example,
`VLLM_FL_PER_OP='fl_qsa_prepare=vendor|flagos'` prefers native QSA preparation
while keeping other operators on their configured providers.

The Qwen4Exp smoke test checks that the original five vLLM function objects survive
model construction and generation. The unfused case uses width-three
convolution, chunked prefill and unmasked routing. The native checks require
CUDA selection through OpManager and zero calls to the monitored FlagGems
implementations.

```bash
python examples/qwen4_native_smoke.py --unfused
python examples/qwen4_native_smoke.py --native
python examples/qwen4_native_smoke.py --native --unfused
```

To check PLE on one H100, run the synthetic model with prefix caching.
Both runs verify that PLE reads the same storage as the corresponding
Mamba group's state indices and check the selected gate provider.

```bash
python examples/qwen4_native_smoke.py --ple
python examples/qwen4_native_smoke.py --ple --native
```

To verify the same five shared calls on the upstream Qwen3-Next model,
run both policies with the FL plugin enabled on one H100. The example
uses synthetic weights and checks the providers recorded during inference.

```bash
VLLM_FL_PREFER=flagos python examples/shared_components_smoke.py
VLLM_FL_PREFER=vendor python examples/shared_components_smoke.py
```

## Where shared optimizations belong

PLE opts into the upstream Mamba state-index gather through its metadata
builder. The upstream gather accepts CUDA and XPU tensors. With prefix
caching enabled, the model state binds a view for each group before building
attention metadata. Without that view the inherited builder uses the block
table. Upstream owns speculative decoding and graph capture. FL keeps no
second builder or private cache configuration.

Qwen4Exp's model state owns request history and query offsets. Its fused
input preparation runs on CUDA-compatible tensors with Triton and skips
host-staged embeddings so upstream can prefetch the rows. The QSA index
cache layout is a separate decision.

For future changes, first check whether the active vLLM runner already
provides the optimization. The following examples describe placement,
without enabling additional policies in this change.

| Related PRs | Reusable work | Where to keep the differences |
| --- | --- | --- |
| [#442](https://github.com/flagos-ai/vllm-plugin-FL/pull/442), [#544](https://github.com/flagos-ai/vllm-plugin-FL/pull/544) | Share per-batch slot mapping and computed-token counts in model state. Bound padding by each group's logical width. | Compilation owns graph capture and invalidates graphs before replacing referenced buffers. |
| [#414](https://github.com/flagos-ai/vllm-plugin-FL/pull/414) | Batch grammar masks for eligible speculative requests in the scheduler. | Keep grammar and draft eligibility with the scheduler and device tuning with the backend. |
| [#638](https://github.com/flagos-ai/vllm-plugin-FL/pull/638) | Select a dense KV path for eligible single-request prefills in the attention backend. | Check cache format, parallelism and context length. Benchmark the copy cost on each backend. |
| [#412](https://github.com/flagos-ai/vllm-plugin-FL/pull/412), [#395](https://github.com/flagos-ai/vllm-plugin-FL/pull/395) | Keep the GDN and convolution calls shared. | Keep launch parameters specific to kernel, device and shape in the backend. |
