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

On CUDA with FlagGems enabled, constructing the FL decoder binds the Qwen4
indexer, Qwen GDN convolution and softmax router functions once per worker
process. Any other users of those module functions in the same process see
the same bindings. The MoE reduction override applies only to layers whose
expert class is the upstream TritonExperts. No component forward is copied.

| OpManager key | FlagGems path | Upstream path |
| --- | --- | --- |
| `fl_qwen4_qsa_prepare` | Fused BF16 preparation without caching step tensors | FP8 main cache |
| `fl_qwen4_qsa_store_cache_rows` | Standalone BF16 indexer writes | Other cache types |
| `fl_qwen4_causal_conv1d_fn` | Standalone BF16 prefill | Existing fused prefill |
| `fl_qwen4_causal_conv1d_update` | BF16 single-step updates | Speculation, explicit output buffers |
| `topk_softmax` | Dense, unmasked routing with at most 32 selections and 1024 experts | Masked routing |
| `moe_sum` | Ordinary Triton expert reduction | Expert maps |

Use `op_backends` to order providers per key. The CUDA provider calls the
original operation. Stateful calls resolve before launch and do not retry a
failed write. QSA sparse attention, GDN recurrence and both expert GEMMs
remain upstream. Run the following additional check to cover unfused QSA
writes, width-three convolution and routing without padding masks.

```bash
python examples/qwen4_native_smoke.py --unfused
```
