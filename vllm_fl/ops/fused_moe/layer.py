# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from vllm/model_executor/layers/fused_moe/layer.py (v0.28.0)

import vllm.model_executor.layers.fused_moe as _fused_moe_pkg

_OrigFusedMoEFactory = (
    getattr(_fused_moe_pkg, "FusedMoEFactory", None) or _fused_moe_pkg.FusedMoE
)
# Backwards-compatible alias for the pre-merge name.
_OrigFusedMoE = _OrigFusedMoEFactory
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)

from .fused_moe_utils import select_unquantized_moe_backend_oot

logger = init_logger(__name__)


class UnquantizedFusedMoEMethodFL(UnquantizedFusedMoEMethod):
    """OOT replacement for UnquantizedFusedMoEMethod that routes computation
    through flaggems operators."""

    def __init__(self, moe: FusedMoEConfig):
        super().__init__(moe)
        self.unquantized_backend, self.experts_cls = select_unquantized_moe_backend_oot(
            moe_config=self.moe
        )

    @property
    def is_monolithic(self) -> bool:
        if self.moe_kernel is None:
            if self.experts_cls is None:
                return True
            return self.experts_cls.is_monolithic()
        return self.moe_kernel.is_monolithic


def FusedMoEFactoryFL(*args, **kwargs) -> MoERunner:
    """
    OOT replacement for the vLLM v0.28.0 ``FusedMoEFactory``.

    The upstream factory remains responsible for constructing the router,
    expert mapping, quantization method and runner. FL only replaces the
    unquantized method for callers that explicitly request this factory.
    """
    runner: MoERunner = _OrigFusedMoEFactory(*args, **kwargs)

    # Quantized models must keep the quantization method chosen upstream.
    if type(runner.routed_experts.quant_method) is UnquantizedFusedMoEMethod:
        fl_quant_method = UnquantizedFusedMoEMethodFL(runner.moe_config)
        runner._replace_quant_method(fl_quant_method)

    return runner


# Compatibility alias for downstream code that used the old FL name.
FusedMoEFL = FusedMoEFactoryFL


__all__ = [
    "FusedMoEFactoryFL",
    "FusedMoEFL",
    "UnquantizedFusedMoEMethodFL",
]
