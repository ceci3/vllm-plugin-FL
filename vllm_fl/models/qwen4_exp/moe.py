# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select the FL router and expert reduction for this layer only."""

import torch

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

from .ops import moe_sum, topk_softmax


class Qwen4TritonExperts(TritonExperts):
    def moe_sum(self, input, output, topk_ids=None, expert_map=None):
        return moe_sum(input, output, topk_ids, expert_map)


class _SoftmaxRouter(FusedTopKRouter):
    def _compute_routing(
        self, hidden_states, router_logits, indices_type, *, input_ids=None
    ):
        tokens = hidden_states.size(0)
        shape = (tokens, self.top_k)
        device = hidden_states.device
        weights = torch.empty(shape, dtype=torch.float32, device=device)
        ids = torch.empty(shape, dtype=indices_type or torch.int32, device=device)
        if not tokens:
            return weights, ids
        rows = torch.empty(shape, dtype=torch.int32, device=device)
        return topk_softmax(weights, ids, rows, router_logits, self.renormalize)


class SparseMoEFL(Qwen4ExpSparseMoeBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        router = self.experts.router
        if type(router) is FusedTopKRouter and router.scoring_func == "softmax":
            self.experts.router = _SoftmaxRouter(
                router.top_k,
                router.global_num_experts,
                router.scoring_func,
                router.renormalize,
                router.eplb_state,
            )
        method = self.experts.routed_experts.quant_method
        if getattr(method, "experts_cls", None) is TritonExperts:
            method.experts_cls = Qwen4TritonExperts
