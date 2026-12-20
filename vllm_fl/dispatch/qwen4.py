# Copyright (c) 2026 BAAI. All rights reserved.
"""Qwen4Exp operator providers. Load device libraries only on first use."""

from functools import cache, partial
from importlib.util import find_spec

import torch

from .types import BackendImplKind, BackendPriority, OpImpl


@cache
def _fl_hyperconnection():
    try:
        from flaggems_vllm.ops.qwen4 import hyperconnection
    except ModuleNotFoundError as error:
        if error.name not in {"flaggems_vllm", "flaggems_vllm.ops.qwen4"}:
            raise
        return None

    return hyperconnection


@cache
def _fl_ple_fusion():
    try:
        from flaggems_vllm.ops.qwen4.ple_fusion import (
            can_use_ple_gate_norm_triton,
            ple_gate_norm,
        )
    except ModuleNotFoundError as error:
        if error.name not in {
            "flaggems_vllm",
            "flaggems_vllm.ops.qwen4",
            "flaggems_vllm.ops.qwen4.ple_fusion",
        }:
            raise
        return None
    return can_use_ple_gate_norm_triton, ple_gate_norm


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, groups: int
) -> torch.Tensor:
    fl = _fl_hyperconnection()
    if fl is not None and x.shape[-1] == weight.numel() and fl.can_use_hc_triton(x, weight):
        return fl.qwen4_grouped_gemma_rmsnorm(x, weight, groups, eps)
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return hc.grouped_gemma_rmsnorm(x, weight, eps, groups)


def _hc_gate_mix(x: torch.Tensor, logits: torch.Tensor, groups: int) -> torch.Tensor:
    fl = _fl_hyperconnection()
    if fl is not None and fl.can_use_hc_triton(x, logits):
        return fl.qwen4_hc_gate_reduce(logits, x, groups)
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return hc.hc_gate_mix(x, logits, groups)


def _hc_combine(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None,
    groups: int,
) -> torch.Tensor:
    fl = _fl_hyperconnection()
    if (
        fl is not None
        and injection is not None
        and fl.can_use_hc_inject_triton(injection, block, residual)
    ):
        return fl.qwen4_hc_inject_combine(injection, block, residual, groups)
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return hc.hc_combine(residual, block, injection, groups)


def _hc_combine_norm(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    fl = _fl_hyperconnection()
    supports_combine_norm = getattr(fl, "can_use_hc_combine_norm_triton", None)
    if (
        supports_combine_norm is not None
        and injection is not None
        and supports_combine_norm(injection, block, residual, weight)
    ):
        return fl.qwen4_hc_combine_norm(residual, block, injection, weight, eps, groups)
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return hc.hc_combine_norm(residual, block, injection, weight, eps, groups)


def _ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms import current_platform

    fusion = _fl_ple_fusion()
    if fusion is not None and getattr(type(current_platform), "requires_aligned_ple", False):
        # The merged projection produces row-strided K and V views. The
        # library kernel accepts dense rows.
        key, value, hidden = key.contiguous(), value.contiguous(), hidden.contiguous()
    if fusion is not None and key.is_contiguous() and hidden.is_contiguous():
        can_use_ple_gate_norm_triton, ple_gate_norm = fusion
        groups = hidden.shape[-1] // value.shape[-1]
        grouped_key = key.unflatten(-1, (groups, value.shape[-1]))
        query = hidden.unflatten(-1, (groups, value.shape[-1]))
        if can_use_ple_gate_norm_triton(
            grouped_key, query, value, norm_key, norm_query, norm_conv, groups
        ):
            gated, normalized = ple_gate_norm(
                grouped_key, query, value, norm_key, norm_query, norm_conv, groups, eps
            )
            return gated.flatten(-2), normalized.flatten(-2)
    from vllm.models.qwen4_exp.common.ops import ple

    return ple.ple_gate(key, value, hidden, norm_key, norm_query, norm_conv, eps)


def bind_component_ops(mlp):
    """Install CUDA consumer bindings before vLLM builds the expert kernel."""
    from vllm.platforms import current_platform

    from vllm_fl.utils import use_flaggems

    if current_platform.is_cuda() and use_flaggems():
        from .bindings import bind_experts, bind_qwen4_ops

        bind_qwen4_ops()
        bind_experts(mlp)


def _prepare(*args, **kwargs):
    try:
        from flaggems_vllm.ops.qwen4.qsa_prepare import _qsa_prepare_uncached
    except ImportError:
        return _native("qsa_prepare", *args, **kwargs)

    # The cached launcher retains the per-step QKV and cache tensors by id.
    return _qsa_prepare_uncached(*args, **kwargs)[:2]


def _store_cache_rows(*args, **kwargs):
    import flaggems_vllm

    return flaggems_vllm.qsa_store_cache_rows(*args, **kwargs)


def _conv(name, *args, **kwargs):
    import flaggems_vllm
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    kwargs.setdefault("null_block_id", NULL_BLOCK_ID)
    kernel = getattr(flaggems_vllm, name, None)
    if kernel is None:
        return _native(name, *args, **kwargs)
    result = kernel(*args, **kwargs)
    if name == "causal_conv1d_update":
        # Without an explicit out, vLLM updates the packed input in place.
        return args[0].copy_(result)
    return result


def _native(name, *args, **kwargs):
    if name == "qsa_store_cache_rows":
        from .bindings import native_store

        return native_store(*args, **kwargs)
    if name == "qsa_prepare":
        from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

        return qsa_prepare(*args, **kwargs)
    if name.startswith("causal_conv1d"):
        from vllm.model_executor.layers.mamba.ops import causal_conv1d

        return getattr(causal_conv1d, name)(*args, **kwargs)

    # OpManager also initializes for other models and CPU-only installs.
    if name == "ple_gate":
        from vllm.models.qwen4_exp.common.ops import ple

        return ple.ple_gate(*args, **kwargs)
    from vllm.models.qwen4_exp.nvidia.ops import hc

    return getattr(hc, name)(*args, **kwargs)


def register_builtins(registry):
    available = find_spec("flaggems_vllm") is not None
    for name, optimized in (
        ("grouped_norm", _grouped_gemma_rmsnorm),
        ("hc_gate_mix", _hc_gate_mix),
        ("hc_combine", _hc_combine),
        ("hc_combine_norm", _hc_combine_norm),
        ("ple_gate", _ple_gate),
        ("qsa_prepare", _prepare),
        ("qsa_store_cache_rows", _store_cache_rows),
        ("causal_conv1d_fn", partial(_conv, "causal_conv1d_fn")),
        ("causal_conv1d_update", partial(_conv, "causal_conv1d_update")),
    ):
        op = f"fl_qwen4_{name}"
        native = partial(_native, "grouped_gemma_rmsnorm" if name == "grouped_norm" else name)
        registry.register_impl(
            OpImpl(
                op, "upstream.vllm", BackendImplKind.REFERENCE, native,
                priority=BackendPriority.REFERENCE,
            )
        )
        if name.startswith(("qsa_", "causal_conv1d")):
            registry.register_impl(
                OpImpl(
                    op, "vendor.cuda", BackendImplKind.VENDOR, native,
                    vendor="cuda", priority=BackendPriority.VENDOR,
                )
            )
        if available:
            registry.register_impl(
                OpImpl(
                    op, "flagos.qwen4", BackendImplKind.DEFAULT, optimized,
                    priority=BackendPriority.DEFAULT,
                )
            )
