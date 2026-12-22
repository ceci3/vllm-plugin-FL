# SPDX-License-Identifier: Apache-2.0
"""Construction-time contracts. Importing this package needs no GPU runtime."""


def register_components():
    """Install shared vLLM extension points once per FL worker, before model load."""
    from vllm.model_executor.custom_op import op_registry_oot

    # Both CustomOp and PluggableLayer register by upstream Python class name.
    # A specialized device implementation registered earlier takes precedence.
    from vllm.platforms import current_platform

    from .gdn import GDNFL, ChunkGatedDeltaRuleFL
    from .moe import RoutedExpertsFL, SoftmaxRouterFL

    implementations = [GDNFL, ChunkGatedDeltaRuleFL, SoftmaxRouterFL, RoutedExpertsFL]
    if current_platform.is_out_of_tree():
        from vllm_fl.ops.fused_moe.layer import UnquantizedFusedMoEMethodFL
        from vllm_fl.ops.fused_moe.router import (
            FusedTopKBiasRouterFL,
            GroupedTopKRouterFL,
        )

        implementations.append(UnquantizedFusedMoEMethodFL)
        if current_platform.device_type != "musa":
            implementations.extend((GroupedTopKRouterFL, FusedTopKBiasRouterFL))
    for impl in implementations:
        base = impl.__base__
        if base.__name__ not in op_registry_oot:
            base.register_oot(impl)
