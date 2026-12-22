# Copyright (c) 2026 BAAI. All rights reserved.
"""PLE gate and normalization providers."""

import flaggems_vllm as gems


def _ple_inputs(key, value, hidden, norm_key, norm_query, norm_conv):
    groups = hidden.shape[-1] // value.shape[-1]
    shape = (groups, value.shape[-1])
    return (
        key.unflatten(-1, shape),
        hidden.unflatten(-1, shape),
        value,
        norm_key,
        norm_query,
        norm_conv,
        groups,
    )


def supports_gate(key, value, hidden, norm_key, norm_query, norm_conv, eps):
    try:
        from flaggems_vllm.ops.qwen4.ple_fusion import can_use_ple_gate_norm_triton
    except ImportError:
        return False
    return (
        callable(getattr(gems, "ple_gate_norm", None))
        and key.is_contiguous()
        and hidden.is_contiguous()
        and can_use_ple_gate_norm_triton(
            *_ple_inputs(key, value, hidden, norm_key, norm_query, norm_conv)
        )
    )


def gate(key, value, hidden, norm_key, norm_query, norm_conv, eps):
    gated, normalized = gems.ple_gate_norm(
        *_ple_inputs(key, value, hidden, norm_key, norm_query, norm_conv), eps
    )
    return gated.flatten(-2), normalized.flatten(-2)
