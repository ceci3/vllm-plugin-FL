# SPDX-License-Identifier: Apache-2.0
"""Scratch space owned by one Qwen4Exp backbone or draft model."""

import torch
from vllm.models.qwen4_exp.nvidia.model import get_qsa_topk_buffer_width


def allocate_qsa_buffer(vllm_config, config, *, enabled: bool) -> torch.Tensor | None:
    """Use the model construction device, preserving the MTP rebinding contract."""
    if not enabled:
        return None
    return torch.empty(
        vllm_config.scheduler_config.max_num_batched_tokens,
        get_qsa_topk_buffer_width(config),
        dtype=torch.int32,
    )


def validate_qsa_buffer(buffer, vllm_config, config, index: int) -> None:
    """Packed rows include a trailing count. Never silently drop that column."""
    rows = vllm_config.scheduler_config.max_num_batched_tokens
    width = get_qsa_topk_buffer_width(config)
    if (
        buffer is None
        or buffer.dtype != torch.int32
        or buffer.ndim != 2
        or buffer.shape[0] < rows
        or buffer.shape[1] != width
        or not buffer.is_contiguous()
    ):
        raise ValueError(
            f"QSA layer {index} needs contiguous int32 top-k storage "
            f"with at least {rows} rows and exactly {width} columns"
        )
