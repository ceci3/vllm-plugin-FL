# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use vLLM router and routed-expert hooks without replacing model MoE blocks."""

import torch

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)

from . import ops


class TritonExpertsFL(TritonExperts):
    def moe_sum(self, input, output, topk_ids=None, expert_map=None):
        return ops.moe_sum(input, output, topk_ids, expert_map)


class SoftmaxRouterFL(FusedTopKRouter):
    def _compute_routing(
        self, hidden_states, router_logits, indices_type, *, input_ids=None
    ):
        if self.scoring_func == "sigmoid":
            return ops.topk_sigmoid(
                hidden_states, router_logits, self.top_k, self.renormalize, indices_type
            )
        if self.scoring_func != "softmax":
            return super()._compute_routing(
                hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        tokens = hidden_states.size(0)
        shape = (tokens, self.top_k)
        device = hidden_states.device
        weights = torch.empty(shape, dtype=torch.float32, device=device)
        ids = torch.empty(shape, dtype=indices_type or torch.int32, device=device)
        if not tokens:
            return weights, ids
        rows = torch.empty(shape, dtype=torch.int32, device=device)
        return ops.topk_softmax(weights, ids, rows, router_logits, self.renormalize)


class RoutedExpertsFL(RoutedExperts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        method = self.quant_method
        if getattr(method, "experts_cls", None) is TritonExperts:
            method.experts_cls = TritonExpertsFL
