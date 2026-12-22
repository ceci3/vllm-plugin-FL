# Copyright (c) 2026 BAAI. All rights reserved.
"""QSA preparation and cache providers."""

import flaggems_vllm as gems
import torch


def supports_prepare(*args, **kwargs):
    try:
        from flaggems_vllm.ops.qwen4.qsa_prepare import _qsa_prepare_uncached
    except ImportError:
        return False
    return (
        callable(_qsa_prepare_uncached)
        and kwargs["main_kv_cache"].dtype == torch.bfloat16
        and kwargs["main_qkv"].dtype == torch.bfloat16
    )


def prepare(*args, **kwargs):
    # The public launcher retains per-step QKV and cache tensors by id.
    from flaggems_vllm.ops.qwen4.qsa_prepare import _qsa_prepare_uncached

    return _qsa_prepare_uncached(*args, **kwargs)[:2]


def supports_store(cache, slots, rows):
    return (
        callable(getattr(gems, "qsa_store_cache_rows", None))
        and cache.dtype == torch.bfloat16
    )


def store(cache, slots, rows):
    return gems.qsa_store_cache_rows(cache, slots, rows)
