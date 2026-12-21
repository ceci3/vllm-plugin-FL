# SPDX-License-Identifier: Apache-2.0
"""Construction-time contracts. Importing this package needs no GPU runtime."""


def register_components():
    """Install shared vLLM extension points once per FL worker, before model load."""
    from vllm.model_executor.custom_op import op_registry_oot

    from .gdn import GDNFL, ChunkGatedDeltaRuleFL
    from .moe import RoutedExpertsFL, SoftmaxRouterFL

    # Both CustomOp and PluggableLayer register by upstream Python class name.
    # A specialized device implementation registered earlier takes precedence.
    for impl in (GDNFL, ChunkGatedDeltaRuleFL, SoftmaxRouterFL, RoutedExpertsFL):
        base = impl.__base__
        if base.__name__ not in op_registry_oot:
            base.register_oot(impl)
