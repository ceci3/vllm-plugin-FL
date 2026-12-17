# Copyright (c) 2026 BAAI. All rights reserved.
"""Torch schemas and meta kernels for Qwen4Exp."""

import torch
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_fl.dispatch import resolve_op


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, groups: int
) -> torch.Tensor:
    return resolve_op("fl_qwen4_grouped_norm")(x, weight, eps, groups)


def _hc_gate_mix(x: torch.Tensor, logits: torch.Tensor, groups: int) -> torch.Tensor:
    return resolve_op("fl_qwen4_hc_gate_mix")(x, logits, groups)


def _hc_combine(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None,
    groups: int,
) -> torch.Tensor:
    return resolve_op("fl_qwen4_hc_combine")(residual, block, injection, groups)


def _hc_combine_norm(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return resolve_op("fl_qwen4_hc_combine_norm")(
        residual, block, injection, weight, eps, groups
    )


def _ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return resolve_op("fl_qwen4_ple_gate")(
        key, value, hidden, norm_key, norm_query, norm_conv, eps
    )


# vLLM 0.35 no longer exports the private fake tensor functions. Keep
# tracing independent of both the selected provider and the CUDA kernels.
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
    ("fl_qwen4_grouped_norm", _grouped_gemma_rmsnorm, _norm_meta),
    ("fl_qwen4_hc_gate_mix", _hc_gate_mix, _mix_meta),
    ("fl_qwen4_hc_combine", _hc_combine, _combine_meta),
    ("fl_qwen4_hc_combine_norm", _hc_combine_norm, _combine_norm_meta),
    ("fl_qwen4_ple_gate", _ple_gate, _ple_meta),
):
    direct_register_custom_op(
        op_name=op_name,
        op_func=implementation,
        mutates_args=[],
        fake_impl=fake,
    )

grouped_gemma_rmsnorm = torch.ops.vllm.fl_qwen4_grouped_norm
hc_gate_mix = torch.ops.vllm.fl_qwen4_hc_gate_mix
hc_combine = torch.ops.vllm.fl_qwen4_hc_combine
hc_combine_norm = torch.ops.vllm.fl_qwen4_hc_combine_norm
ple_gate = torch.ops.vllm.fl_qwen4_ple_gate
