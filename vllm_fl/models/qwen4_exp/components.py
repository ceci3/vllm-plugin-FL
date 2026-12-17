# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp backend catalog. Keep device-specific imports lazy."""

from vllm_fl.components.layers import Backend, ComponentFactory


def _gdn():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    return QwenGatedDeltaNetAttention


def _gqa():
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    return Qwen3NextAttention


def _qsa():
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    return Qwen4ExpQSAAttention


def _thead_qsa():
    from .thead_qsa import Qwen4ExpQSAAttention

    return Qwen4ExpQSAAttention


def _moe():
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

    return Qwen4ExpSparseMoeBlock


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
        Backend("gdn", "upstream.gdn", _gdn),
        Backend("gqa", "upstream.gqa", _gqa),
        Backend("qsa", "upstream.qsa", _qsa),
        Backend("qsa", "thead.qsa", _thead_qsa, vendor="thead"),
        Backend("moe", "upstream.moe", _moe),
        Backend("mega_moe", "upstream.mega_moe", _mega_moe),
        Backend("ihc", "fl.ihc", _ihc),
        Backend("ple", "fl.ple", _ple),
    ]
)
