# Copyright (c) 2026 BAAI. All rights reserved.

"""
Reference backend operator registrations.

This module registers all REFERENCE (PyTorch) implementations.
"""

from __future__ import annotations

from vllm_fl.dispatch.backends.upstream import COMPONENT_OPS
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def _supports_moe(*args, **kw):
    # Padding masks and expert maps require the native MoE ABI.
    return "is_padding" not in kw and "expert_map" not in kw


def _reference_w8a8_moe_experts(*, activation, global_num_experts, **kwargs):
    """Use the independent PyTorch W8A8 path when policy requests reference."""
    if activation != "silu":
        raise NotImplementedError("Reference W8A8 MoE supports SwiGLU only")
    del global_num_experts

    from vllm_fl.quantization.w8a8.moe_experts import _native_w8a8_fused_experts

    return _native_w8a8_fused_experts(**kwargs)


def _reference_qsa_prepare(
    attn, projected_qk, positions, qkv, main_slots, raw, compressed
):
    return attn.prepare_unfused(projected_qk, positions, qkv, raw, compressed)


def register_builtins(registry) -> None:
    """
    Register all PyTorch (REFERENCE) operator implementations.

    Args:
        registry: Registry to register into
    """
    from .reference import ReferenceBackend

    backend = ReferenceBackend()
    is_avail = backend.is_available

    # An absent optional helper must not disable unrelated fallbacks.
    op_names = (
        "dynamic_per_token_quant_int8",
        "silu_and_mul",
        "gelu_and_mul",
        "rms_norm",
        "rotary_embedding",
        "attention_backend",
        "moe_align_block_size",
        "moe_sum",
        "topk_softmax",
        "invoke_fused_moe_triton_kernel",
        "grouped_topk",
    )
    impls = [
        OpImpl(
            op_name="qsa_prepare",
            impl_id="reference.unfused",
            kind=BackendImplKind.REFERENCE,
            fn=_reference_qsa_prepare,
            priority=BackendPriority.REFERENCE,
        ),
    ]
    for op_name in op_names:
        fn = getattr(backend, op_name, None)
        if fn is None:
            continue
        impls.append(
            OpImpl(
                op_name=op_name,
                impl_id="reference.torch",
                kind=BackendImplKind.REFERENCE,
                fn=fn,
                available=is_avail,
                supports=_supports_moe
                if op_name in ("topk_softmax", "moe_sum")
                else None,
                vendor=None,
                priority=BackendPriority.REFERENCE,
            )
        )

    impls.append(
        OpImpl(
            op_name="w8a8_moe_experts",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=_reference_w8a8_moe_experts,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.REFERENCE,
        )
    )

    impls.extend(
        OpImpl(
            op,
            "upstream.vllm",
            BackendImplKind.REFERENCE,
            fn,
            priority=BackendPriority.REFERENCE,
        )
        for op, fn in COMPONENT_OPS.items()
    )
    registry.register_many(impls)
