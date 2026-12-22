# Copyright (c) 2026 BAAI. All rights reserved.

"""
CUDA backend operator registrations.

This module registers all VENDOR (CUDA) implementations.
"""

from __future__ import annotations

from vllm_fl.dispatch.backends.upstream import COMPONENT_OPS
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def register_builtins(registry) -> None:
    """
    Register all CUDA (VENDOR) operator implementations.

    Args:
        registry: Registry to register into
    """
    from .cuda import CudaBackend

    backend = CudaBackend()
    is_avail = backend.is_available

    impls = [
        # Activation
        OpImpl(
            op_name="silu_and_mul",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.silu_and_mul,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.gelu_and_mul,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # Normalization
        OpImpl(
            op_name="rms_norm",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.rms_norm,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # Rotary Embedding
        OpImpl(
            op_name="rotary_embedding",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.rotary_embedding,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # Attention Backend
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.attention_backend,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # MoE align
        OpImpl(
            op_name="moe_align_block_size",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.moe_align_block_size,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # MoE sum
        OpImpl(
            op_name="moe_sum",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.moe_sum,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # topk softmax
        OpImpl(
            op_name="topk_softmax",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.topk_softmax,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # invoke fused moe triton kernel
        OpImpl(
            op_name="invoke_fused_moe_triton_kernel",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.invoke_fused_moe_triton_kernel,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
        # grouped topk
        OpImpl(
            op_name="grouped_topk",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.grouped_topk,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        ),
    ]

    impls.extend(
        OpImpl(
            op_name=op,
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=native,
            available=is_avail,
            vendor="cuda",
            priority=BackendPriority.VENDOR,
        )
        for op, native in COMPONENT_OPS.items()
    )
    registry.register_many(impls)
