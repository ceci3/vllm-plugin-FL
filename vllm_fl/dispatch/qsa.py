# Copyright (c) 2026 BAAI. All rights reserved.
"""QSA preparation and cache providers."""

import torch

from .component_ops import _flagos


def _supports_prepare(*args, **kwargs):
    return (
        kwargs["main_kv_cache"].dtype == torch.bfloat16
        and kwargs["main_qkv"].dtype == torch.bfloat16
    )


def _prepare(kernel, *args, **kwargs):
    # The cached launcher retains per-step QKV and cache tensors by id.
    return kernel(*args, **kwargs)[:2]


def _native_prepare(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

    return qsa_prepare(*args, **kwargs)


def _native_store(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows

    return qsa_store_cache_rows(*args, **kwargs)


def providers():
    yield (
        "fl_qsa_prepare",
        _native_prepare,
        _flagos(
            "flaggems_vllm.ops.qwen4.qsa_prepare",
            "_qsa_prepare_uncached",
            _supports_prepare,
            _prepare,
        ),
    )
    yield (
        "fl_qsa_store_cache_rows",
        _native_store,
        _flagos(
            "flaggems_vllm",
            "qsa_store_cache_rows",
            lambda cache, slots, rows: cache.dtype == torch.bfloat16,
        ),
    )
