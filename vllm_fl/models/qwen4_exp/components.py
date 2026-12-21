# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp backend catalog. Resolve FL classes lazily, independent of kernel policy."""

from vllm_fl.components.layers import Backend, ComponentFactory


def _register_oot(base, implementation):
    # vLLM keys both registries by the upstream Python class name. A device
    # plugin may already own this entry. Never replace its implementation.
    from vllm.model_executor.custom_op import op_registry_oot

    existing = op_registry_oot.get(base.__name__)
    if existing is None:
        base.register_oot(implementation)
    return existing is None or existing is implementation


def _gdn():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ChunkGatedDeltaRule,
        QwenGatedDeltaNetAttention,
    )

    from .gdn import GDNFL, ChunkGatedDeltaRuleFL

    if _register_oot(QwenGatedDeltaNetAttention, GDNFL):
        _register_oot(ChunkGatedDeltaRule, ChunkGatedDeltaRuleFL)
    return QwenGatedDeltaNetAttention


def _gqa():
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    return Qwen3NextAttention


def _qsa():
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import resolve_obj_by_qualname

    override = getattr(type(current_platform), "qwen4_qsa_cls", None)
    if override:
        return resolve_obj_by_qualname(override)
    from .qsa import QSAFL

    return QSAFL


def _moe():
    from .moe import FusedTopKRouter, SoftmaxRouterFL, SparseMoEFL

    _register_oot(FusedTopKRouter, SoftmaxRouterFL)
    return SparseMoEFL


def _mega_moe():
    from vllm.models.qwen4_exp.nvidia.mega_moe import Qwen4ExpMegaMoeBlock

    return Qwen4ExpMegaMoeBlock


def _ihc():
    from .hyperconnection import GatedResidual

    return GatedResidual


def _ple():
    from .ple_layer import Qwen4ExpPLELayer

    return Qwen4ExpPLELayer


FACTORY = ComponentFactory(
    [
        Backend("gdn", "gdn", _gdn),
        Backend("gqa", "upstream.gqa", _gqa),
        Backend("qsa", "qsa", _qsa),
        Backend("moe", "moe", _moe),
        Backend("mega_moe", "upstream.mega_moe", _mega_moe),
        Backend("ihc", "fl.ihc", _ihc),
        Backend("ple", "fl.ple", _ple),
    ]
)
