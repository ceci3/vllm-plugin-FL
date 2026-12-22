# SPDX-License-Identifier: Apache-2.0
"""Shared operator entry points and Torch schemas. No model imports."""

import torch

from vllm.utils.torch_utils import direct_register_custom_op

from vllm_fl.dispatch import get_default_manager


def _call(name, *args, **kwargs):
    return get_default_manager().call_once(name, *args, **kwargs)


def packed_decode(**kwargs):
    return _call("fl_gdn_packed_decode", **kwargs)


def chunk_gated_delta_rule(native, *args, **kwargs):
    return _call("fl_gdn_chunk_gated_delta_rule", native, *args, **kwargs)


def causal_conv1d_fn(x, weight, bias, *args, **kwargs):
    return _call("fl_gdn_causal_conv1d_fn", x, weight, bias, *args, **kwargs)


def causal_conv1d_update(x, state, weight, bias=None, activation=None, *args, **kwargs):
    return _call(
        "fl_gdn_causal_conv1d_update",
        x,
        state,
        weight,
        bias,
        activation,
        *args,
        **kwargs,
    )


def topk_sigmoid(hidden_states, logits, topk, renormalize, indices_type):
    return _call(
        "topk_sigmoid", hidden_states, logits, topk, renormalize, indices_type
    )[:2]


def topk_softmax(weights, ids, rows, logits, renormalize=False):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        get_moe_padding_mask,
    )

    mask = get_moe_padding_mask(ids.shape[0])
    extra = {} if mask is None else {"is_padding": mask}
    return _call("topk_softmax", weights, ids, rows, logits, renormalize, **extra)


def moe_sum(input, output, topk_ids=None, expert_map=None):
    extra = (
        {} if expert_map is None else {"topk_ids": topk_ids, "expert_map": expert_map}
    )
    return _call("moe_sum", input, output, **extra)


def qsa_prepare(*args, **kwargs):
    return _call("fl_qsa_prepare", *args, **kwargs)


def store_cache_rows(cache, slot_mapping, rows):
    return _call("fl_qsa_store_cache_rows", cache, slot_mapping, rows)


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, groups: int
) -> torch.Tensor:
    return _call("fl_ihc_grouped_norm", x, weight, eps, groups)


def _hc_gate_mix(x: torch.Tensor, logits: torch.Tensor, groups: int) -> torch.Tensor:
    return _call("fl_ihc_gate_mix", x, logits, groups)


def _hc_combine(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None,
    groups: int,
) -> torch.Tensor:
    return _call("fl_ihc_combine", residual, block, injection, groups)


def _hc_combine_norm(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _call("fl_ihc_combine_norm", residual, block, injection, weight, eps, groups)


def _ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Projection splits are strided views. Use the same gate layout on every device.
    key, value, hidden = key.contiguous(), value.contiguous(), hidden.contiguous()
    return _call(
        "fl_ple_gate", key, value, hidden, norm_key, norm_query, norm_conv, eps
    )


# Keep tracing independent of private upstream helpers and device kernels.
def _norm_meta(x, weight, eps, groups):
    return x.new_empty(x.shape)


def _mix_meta(x, logits, groups):
    return x.new_empty((x.shape[0], x.shape[1] // groups))


def _combine_meta(residual, block, injection, groups):
    return residual.new_empty(residual.shape)


def _combine_norm_meta(residual, block, injection, weight, eps, groups):
    return residual.new_empty(residual.shape), residual.new_empty(residual.shape)


def _ple_meta(key, value, hidden, norm_key, norm_query, norm_conv, eps):
    return torch.empty_like(hidden), torch.empty_like(hidden)


for op_name, implementation, fake in (
    ("fl_ihc_grouped_norm", _grouped_gemma_rmsnorm, _norm_meta),
    ("fl_ihc_gate_mix", _hc_gate_mix, _mix_meta),
    ("fl_ihc_combine", _hc_combine, _combine_meta),
    ("fl_ihc_combine_norm", _hc_combine_norm, _combine_norm_meta),
    ("fl_ple_gate", _ple_gate, _ple_meta),
):
    direct_register_custom_op(
        op_name=op_name,
        op_func=implementation,
        mutates_args=[],
        fake_impl=fake,
    )

grouped_gemma_rmsnorm = torch.ops.vllm.fl_ihc_grouped_norm
hc_gate_mix = torch.ops.vllm.fl_ihc_gate_mix
hc_combine = torch.ops.vllm.fl_ihc_combine
hc_combine_norm = torch.ops.vllm.fl_ihc_combine_norm
ple_gate = torch.ops.vllm.fl_ple_gate
