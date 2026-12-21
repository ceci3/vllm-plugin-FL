# Copyright (c) 2026 BAAI. All rights reserved.
"""Qwen4Exp operator providers. Load device libraries only on first use."""

from functools import partial

import torch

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


def _supports_prepare(*args, **kwargs):
    return (
        kwargs["main_kv_cache"].dtype == torch.bfloat16
        and kwargs["main_qkv"].dtype == torch.bfloat16
    )


def _prepare(kernel, *args, **kwargs):
    # The cached launcher retains per-step QKV and cache tensors by id.
    return kernel(*args, **kwargs)[:2]


def _native(name, *args, **kwargs):
    if name == "qsa_store_cache_rows":
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows

        return qsa_store_cache_rows(*args, **kwargs)
    if name == "qsa_prepare":
        from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

        return qsa_prepare(*args, **kwargs)
    # OpManager also initializes for other models and CPU-only installs.
    if name == "ple_gate":
        from vllm.models.qwen4_exp.common.ops import ple

        return ple.ple_gate(*args, **kwargs)
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return getattr(hc, name)(*args, **kwargs)


def providers():
    gems = "flaggems_vllm"
    hc = gems + ".ops.qwen4.hyperconnection"
    for name, optimized in (
        (
            "grouped_norm",
            _flagos(
                hc,
                "qwen4_grouped_gemma_rmsnorm",
                _supports_norm,
                lambda fn, x, w, eps, g: fn(x, w, g, eps),
            ),
        ),
        (
            "hc_gate_mix",
            _flagos(
                hc,
                "qwen4_hc_gate_reduce",
                _supports_mix,
                lambda fn, x, logits, g: fn(logits, x, g),
            ),
        ),
        (
            "hc_combine",
            _flagos(
                hc,
                "qwen4_hc_inject_combine",
                _supports_combine,
                lambda fn, r, b, i, g: fn(i, b, r, g),
            ),
        ),
        (
            "hc_combine_norm",
            _flagos(hc, "qwen4_hc_combine_norm", _supports_combine_norm),
        ),
        (
            "ple_gate",
            _flagos(
                gems + ".ops.qwen4.ple_fusion",
                "ple_gate_norm",
                _supports_ple,
                _ple_gate,
            ),
        ),
        (
            "qsa_prepare",
            _flagos(
                gems + ".ops.qwen4.qsa_prepare",
                "_qsa_prepare_uncached",
                _supports_prepare,
                _prepare,
            ),
        ),
        (
            "qsa_store_cache_rows",
            _flagos(
                gems,
                "qsa_store_cache_rows",
                lambda cache, slots, rows: cache.dtype == torch.bfloat16,
            ),
        ),
    ):
        native = partial(
            _native, "grouped_gemma_rmsnorm" if name == "grouped_norm" else name
        )
        yield f"fl_qwen4_{name}", native, optimized
