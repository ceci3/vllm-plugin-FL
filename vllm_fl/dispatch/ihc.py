# Copyright (c) 2026 BAAI. All rights reserved.
"""iHC providers for vLLM grouped residual connections."""

from .component_ops import _flagos, _module


def _hc_supports(check, *args):
    predicate = getattr(_module("flaggems_vllm.ops.qwen4.hyperconnection"), check, None)
    return callable(predicate) and predicate(*args)


def _supports_norm(x, weight, eps, groups):
    return x.shape[-1] == weight.numel() and _hc_supports(
        "can_use_hc_triton", x, weight
    )


def _supports_mix(x, logits, groups):
    return _hc_supports("can_use_hc_triton", x, logits)


def _supports_combine(residual, block, injection, groups):
    return injection is not None and _hc_supports(
        "can_use_hc_inject_triton", injection, block, residual
    )


def _supports_combine_norm(residual, block, injection, weight, eps, groups):
    return injection is not None and _hc_supports(
        "can_use_hc_combine_norm_triton", injection, block, residual, weight
    )


def _native(name, *args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return getattr(hc, name)(*args, **kwargs)


def providers():
    from functools import partial

    hc = "flaggems_vllm.ops.qwen4.hyperconnection"
    for op, name, optimized in (
        (
            "fl_ihc_grouped_norm",
            "grouped_gemma_rmsnorm",
            _flagos(
                hc,
                "qwen4_grouped_gemma_rmsnorm",
                _supports_norm,
                lambda fn, x, w, eps, g: fn(x, w, g, eps),
            ),
        ),
        (
            "fl_ihc_gate_mix",
            "hc_gate_mix",
            _flagos(
                hc,
                "qwen4_hc_gate_reduce",
                _supports_mix,
                lambda fn, x, logits, g: fn(logits, x, g),
            ),
        ),
        (
            "fl_ihc_combine",
            "hc_combine",
            _flagos(
                hc,
                "qwen4_hc_inject_combine",
                _supports_combine,
                lambda fn, r, b, i, g: fn(i, b, r, g),
            ),
        ),
        (
            "fl_ihc_combine_norm",
            "hc_combine_norm",
            _flagos(hc, "qwen4_hc_combine_norm", _supports_combine_norm),
        ),
    ):
        yield op, partial(_native, name), optimized
