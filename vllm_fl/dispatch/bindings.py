# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp operator calls and input constraints."""

import torch

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.router import fused_topk_router as router

from . import get_default_manager, resolve_op
from .types import BackendImplKind


def _native_only(name, upstream=None):
    # Preserve policy exclusions even when the optimized kernel cannot run.
    # Masked routing and mapped reduction need the full vLLM calling convention.
    for impl in get_default_manager().resolve_candidates(name):
        if impl.kind == BackendImplKind.VENDOR:
            return upstream if upstream is not None else impl.fn
        if impl.impl_id == "upstream.vllm":
            return impl.fn
    raise RuntimeError(f"{name} requires a native provider for these inputs")


def store_cache_rows(cache, slot_mapping, rows):
    if cache.dtype != torch.bfloat16:
        return _native_only("fl_qwen4_qsa_store_cache_rows")(cache, slot_mapping, rows)
    return resolve_op("fl_qwen4_qsa_store_cache_rows")(cache, slot_mapping, rows)


def qsa_prepare(*args, **kwargs):
    # FP8 caches require a cache-typed Q, not a projection-typed Q.
    if (
        kwargs["main_kv_cache"].dtype != torch.bfloat16
        or kwargs["main_qkv"].dtype != torch.bfloat16
    ):
        return _native_only("fl_qwen4_qsa_prepare")(*args, **kwargs)
    return resolve_op("fl_qwen4_qsa_prepare")(*args, **kwargs)


def causal_conv1d_fn(x, weight, bias, *args, **kwargs):
    slots = kwargs.get("cache_indices")
    if (
        args
        or x.dtype != torch.bfloat16
        or not 2 <= weight.shape[-1] <= 7
        or slots is None
        or not slots.is_contiguous()
    ):
        return _native_only("fl_qwen4_causal_conv1d_fn")(
            x, weight, bias, *args, **kwargs
        )
    return resolve_op("fl_qwen4_causal_conv1d_fn")(x, weight, bias, **kwargs)


def causal_conv1d_update(
    x, conv_state, weight, bias=None, activation=None, *args, **kw
):
    slots = kw.get("conv_state_indices")
    if (
        args
        or slots is None
        or not slots.is_contiguous()
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or conv_state.dtype != x.dtype
        or not 2 <= weight.shape[-1] <= 7
        or kw.get("num_accepted_tokens") is not None
        or kw.get("query_start_loc") is not None
        or kw.get("out") is not None
    ):
        return _native_only("fl_qwen4_causal_conv1d_update")(
            x, conv_state, weight, bias, activation, *args, **kw
        )
    return resolve_op("fl_qwen4_causal_conv1d_update")(
        x, conv_state, weight, bias, activation, **kw
    )


def topk_softmax(
    topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False
):
    if (
        topk_weights.shape[1] > 32
        or gating_output.shape[1] > 1024
        or not gating_output.is_contiguous()
        or router.get_moe_padding_mask(topk_indices.shape[0]) is not None
    ):
        fn = _native_only("topk_softmax", router.vllm_topk_softmax)
    else:
        fn = resolve_op("topk_softmax")
    return fn(
        topk_weights, topk_indices, token_expert_indices, gating_output, renormalize
    )


class Qwen4TritonExperts(TritonExperts):
    def moe_sum(self, input, output, topk_ids=None, expert_map=None):
        if expert_map is not None:
            fn = _native_only("moe_sum", super().moe_sum)
            return fn(input, output, topk_ids, expert_map)
        return resolve_op("moe_sum")(input, output)
