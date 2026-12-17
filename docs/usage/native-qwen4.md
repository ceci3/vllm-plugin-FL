# Qwen4Exp on native NVIDIA vLLM

For vLLM 0.35.0, set `VLLM_FL_NATIVE_QWEN4=1` before importing vLLM in the
frontend and all workers. This keeps native CUDA platform discovery, scheduling,
worker setup and native kernels. The FL general plugin registers the text,
multimodal and MTP models plus the Qwen video loader. Other plugin registrations
are intentionally omitted in this mode. Leave the variable unset for the
normal multi-vendor plugin path.

From the FL checkout inside the container with vLLM 0.35.0 installed, use a
separate environment for the plugin entry points. This assumes setuptools,
setuptools-scm and torch are already available, and uses an SCM fallback for
source archives.

```bash
python3 -m venv --without-pip --system-site-packages /workspace/fl-env
export VLLM_FL_NATIVE_QWEN4=1
python3 -m pip --python /workspace/fl-env/bin/python install modelscope==1.35.3
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+refactor python3 -m pip \
    --python /workspace/fl-env/bin/python install --no-build-isolation --no-deps -e .
source /workspace/fl-env/bin/activate
python -m unittest discover -s tests/architecture -v
python -m pytest --noconftest -o addopts='' -q tests/unit_tests/models/test_qwen4_exp_*.py
```

Use `python -m vllm.entrypoints.cli.main` through this interpreter. A system
`vllm` executable may point at a different Python environment.

At construction, `platform_vendor` reads vLLM's selected platform. The
component factory resolves the model catalog and loads only selected classes.
`SharedBuffer` exposes the backbone's scratch tensor only to its QSA layers.
These sequential layers reuse packed int32 top-k rows, not KV cache contents. The draft predictor
initially allocates separate storage for upstream rebinding. Both paths use the
upstream width calculation, including the valid-count column. A missing or
incompatible buffer fails at construction. Non-indexed layers need no buffer.

The architecture suite covers backend selection, registration scope, buffer
contracts and CUDA iHC combine numerics. The targeted routing tests run without
the repository-wide multi-vendor fixtures. Neither suite requires checkpoint
weights or measures end-to-end serving performance.

## Single-GPU inference check

Run `python examples/qwen4_native_smoke.py` in the activated environment.
The script builds one linear layer followed by two QSA layers. It checks
that both QSA layers use the same CUDA top-k tensor, verifies the FL model
module in-process and generates three greedy tokens
for each of two prompts. It uses eager BF16, Triton MoE and GDN, FlashAttention
and the native sampler. The single-process setting allows inspection without
enabling pickle-based RPC. This verifies execution and token bounds only.
It does not validate checkpoint accuracy, MTP decoding or multi-GPU execution.
