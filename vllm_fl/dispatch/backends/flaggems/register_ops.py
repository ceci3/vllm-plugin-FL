# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems backend operator registrations.

This module registers all DEFAULT (FlagGems) implementations.
Only impls for which can_register_flaggems_op(op_name) is True are passed to the registry.
"""

from __future__ import annotations

from vllm.logger import init_logger

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl
from vllm_fl.utils import can_register_flaggems_op

logger = init_logger(__name__)


def register_builtins(registry) -> None:
    """
    Register all FlagGems (DEFAULT) operator implementations.

    Args:
        registry: Registry to register into
    """
    import flaggems_vllm

    from .flaggems import FlagGemsBackend

    logger.info_once(
        "FlagGems-vllm integration activated: package=%s",
        getattr(flaggems_vllm, "__file__", "<unknown>"),
    )

    backend = FlagGemsBackend()
    is_avail = backend.is_available
    from .impl import fused_moe, gdn, ihc, ple, qsa
    from .impl.w8a8_moe import w8a8_moe_experts

    impls = [
        # Quantization
        OpImpl(
            op_name="dynamic_per_token_quant_int8",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.dynamic_per_token_quant_int8,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT + 10,
        ),
        OpImpl(
            op_name="dynamic_per_token_quant_int8",
            impl_id="default.flagos_triton",
            kind=BackendImplKind.DEFAULT,
            fn=backend.dynamic_per_token_quant_int8_triton,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Activation
        OpImpl(
            op_name="silu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.silu_and_mul,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.gelu_and_mul,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Normalization
        OpImpl(
            op_name="rms_norm",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.rms_norm,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Rotary Embedding
        OpImpl(
            op_name="rotary_embedding",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.rotary_embedding,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Attention Backend
        OpImpl(
            op_name="attention_backend",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.attention_backend,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # MoE align
        OpImpl(
            op_name="moe_align_block_size",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.moe_align_block_size,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # MoE sum
        OpImpl(
            op_name="moe_sum",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.moe_sum,
            available=is_avail,
            supports=fused_moe.supports_moe_sum,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # topk softmax
        OpImpl(
            op_name="topk_softmax",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.topk_softmax,
            available=is_avail,
            supports=fused_moe.supports_topk_softmax,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # invoke fused moe triton kernel
        OpImpl(
            op_name="invoke_fused_moe_triton_kernel",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.invoke_fused_moe_triton_kernel,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # grouped topk
        OpImpl(
            op_name="grouped_topk",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.grouped_topk,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="w8a8_moe_experts",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=w8a8_moe_experts,
            available=is_avail,
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
    ]

    impls.extend(
        OpImpl(
            op,
            impl_id,
            BackendImplKind.DEFAULT,
            fn,
            priority=BackendPriority.DEFAULT,
            supports=supports,
            available=is_avail,
        )
        for op, impl_id, fn, supports in (
            (
                "fl_gdn_chunk_gated_delta_rule",
                "flagos.gdn",
                gdn.chunk,
                gdn.supports_chunk,
            ),
            ("fl_gdn_causal_conv1d_fn", "flagos.gdn", gdn.conv, gdn.supports_conv),
            (
                "fl_gdn_causal_conv1d_update",
                "flagos.gdn",
                gdn.update,
                gdn.supports_update,
            ),
            ("fl_ihc_grouped_norm", "flagos.ihc", ihc.norm, ihc.supports_norm),
            ("fl_ihc_gate_mix", "flagos.ihc", ihc.mix, ihc.supports_mix),
            ("fl_ihc_combine", "flagos.ihc", ihc.combine, ihc.supports_combine),
            (
                "fl_ihc_combine_norm",
                "flagos.ihc",
                ihc.combine_norm,
                ihc.supports_combine_norm,
            ),
            ("fl_ple_gate", "flagos.ple", ple.gate, ple.supports_gate),
            ("fl_qsa_prepare", "flagos.qsa", qsa.prepare, qsa.supports_prepare),
            ("fl_qsa_store_cache_rows", "flagos.qsa", qsa.store, qsa.supports_store),
        )
    )

    filtered = [impl for impl in impls if can_register_flaggems_op(impl.op_name)]
    registry.register_many(filtered)
