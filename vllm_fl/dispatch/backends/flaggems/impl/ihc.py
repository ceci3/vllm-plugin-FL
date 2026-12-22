# Copyright (c) 2026 BAAI. All rights reserved.
"""iHC providers for vLLM grouped residual connections."""

import flaggems_vllm as gems

# Only the eligibility checks are internal to FlagGems-vllm.
try:
    from flaggems_vllm.ops.qwen4 import hyperconnection as hc
except ImportError:
    hc = None


def supports_norm(x, weight, eps, groups):
    return (
        callable(getattr(gems, "qwen4_grouped_gemma_rmsnorm", None))
        and x.shape[-1] == weight.numel()
        and callable(getattr(hc, "can_use_hc_triton", None))
        and hc.can_use_hc_triton(x, weight)
    )


def norm(x, weight, eps, groups):
    return gems.qwen4_grouped_gemma_rmsnorm(x, weight, groups, eps)


def supports_mix(x, logits, groups):
    return (
        callable(getattr(gems, "qwen4_hc_gate_reduce", None))
        and callable(getattr(hc, "can_use_hc_triton", None))
        and hc.can_use_hc_triton(x, logits)
    )


def mix(x, logits, groups):
    return gems.qwen4_hc_gate_reduce(logits, x, groups)


def supports_combine(residual, block, injection, groups):
    return (
        injection is not None
        and callable(getattr(gems, "qwen4_hc_inject_combine", None))
        and callable(getattr(hc, "can_use_hc_inject_triton", None))
        and hc.can_use_hc_inject_triton(injection, block, residual)
    )


def combine(residual, block, injection, groups):
    return gems.qwen4_hc_inject_combine(injection, block, residual, groups)


def supports_combine_norm(residual, block, injection, weight, eps, groups):
    return (
        injection is not None
        and callable(getattr(gems, "qwen4_hc_combine_norm", None))
        and callable(getattr(hc, "can_use_hc_combine_norm_triton", None))
        and hc.can_use_hc_combine_norm_triton(injection, block, residual, weight)
    )


def combine_norm(*args, **kwargs):
    return gems.qwen4_hc_combine_norm(*args, **kwargs)
