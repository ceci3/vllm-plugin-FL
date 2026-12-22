# Copyright (c) 2026 BAAI. All rights reserved.
"""PLE gate and normalization providers."""

from .component_ops import _flagos, _module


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


def _supports_ple(key, value, hidden, norm_key, norm_query, norm_conv, eps):
    check = getattr(
        _module("flaggems_vllm.ops.qwen4.ple_fusion"),
        "can_use_ple_gate_norm_triton",
        None,
    )
    return (
        check is not None
        and key.is_contiguous()
        and hidden.is_contiguous()
        and check(*_ple_inputs(key, value, hidden, norm_key, norm_query, norm_conv))
    )


def _ple_gate(kernel, key, value, hidden, norm_key, norm_query, norm_conv, eps):
    gated, normalized = kernel(
        *_ple_inputs(key, value, hidden, norm_key, norm_query, norm_conv), eps
    )
    return gated.flatten(-2), normalized.flatten(-2)


def _native(*args, **kwargs):
    from vllm.models.qwen4_exp.common.ops import ple

    return ple.ple_gate(*args, **kwargs)


def providers():
    yield (
        "fl_ple_gate",
        _native,
        _flagos(
            "flaggems_vllm.ops.qwen4.ple_fusion",
            "ple_gate_norm",
            _supports_ple,
            _ple_gate,
        ),
    )
