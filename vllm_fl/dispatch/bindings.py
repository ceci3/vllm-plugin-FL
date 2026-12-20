# SPDX-License-Identifier: Apache-2.0
"""Bind the CUDA Qwen4Exp worker's call sites, without replacing component forwards."""

from functools import cache

import torch
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.router import fused_topk_router as router
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.model_executor.layers.mamba.ops import causal_conv1d as conv
from vllm.models.qwen4_exp.nvidia import qsa_indexer
from vllm.models.qwen4_exp.nvidia.ops import qsa
from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare as native_prepare

from . import resolve_op

_native_topk = router.vllm_topk_softmax
# The unfused indexer imports this helper inside forward. Capture the
# original before rebinding so the upstream policy cannot recurse.
native_store = qsa.qsa_store_cache_rows


def store_cache_rows(cache, slot_mapping, rows):
    if cache.dtype != torch.bfloat16:
        return native_store(cache, slot_mapping, rows)
    return resolve_op("fl_qwen4_qsa_store_cache_rows")(cache, slot_mapping, rows)


def qsa_prepare(*args, **kwargs):
    # FP8 caches require a cache-typed Q, not a projection-typed Q.
    if (
        kwargs["main_kv_cache"].dtype != torch.bfloat16
        or kwargs["main_qkv"].dtype != torch.bfloat16
    ):
        return native_prepare(*args, **kwargs)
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
        return conv.causal_conv1d_fn(x, weight, bias, *args, **kwargs)
    return resolve_op("fl_qwen4_causal_conv1d_fn")(x, weight, bias, **kwargs)


def causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, *args, **kw):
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
        return conv.causal_conv1d_update(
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
        fn = _native_topk
    else:
        fn = resolve_op("topk_softmax")
    return fn(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize)


@cache
def bind_qwen4_ops():
    # vLLM imports these functions into the consuming modules. Bind once
    # before the first forward, not inside the compiled model.
    router.vllm_topk_softmax = topk_softmax
    qsa_indexer.qsa_prepare = qsa_prepare
    qsa.qsa_store_cache_rows = store_cache_rows
    gdn.causal_conv1d_fn = causal_conv1d_fn
    gdn.causal_conv1d_update = causal_conv1d_update


class Qwen4TritonExperts(TritonExperts):
    def moe_sum(self, input, output, topk_ids=None, expert_map=None):
        if expert_map is not None:
            return super().moe_sum(input, output, topk_ids, expert_map)
        return resolve_op("moe_sum")(input, output)


def bind_experts(mlp):
    routed = getattr(getattr(mlp, "experts", None), "routed_experts", None)
    method = getattr(routed, "quant_method", None)
    if getattr(method, "experts_cls", None) is TritonExperts:
        method.experts_cls = Qwen4TritonExperts
