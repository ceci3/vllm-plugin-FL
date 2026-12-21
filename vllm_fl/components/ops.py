# SPDX-License-Identifier: Apache-2.0
"""Model-independent operator entry points. No model or device imports at startup."""

from vllm_fl.dispatch import get_default_manager


def _call(name, *args, **kwargs):
    return get_default_manager().call_once(name, *args, **kwargs)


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
