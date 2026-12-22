# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp backend catalog. Resolve FL classes lazily, independent of kernel policy."""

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
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import resolve_obj_by_qualname

    override = getattr(type(current_platform), "qwen4_qsa_cls", None)
    if override:
        return resolve_obj_by_qualname(override)
    from vllm_fl.components.qsa import QSAFL

    return QSAFL


def _moe():
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

    return Qwen4ExpSparseMoeBlock


def _mega_moe():
    from vllm.models.qwen4_exp.nvidia.mega_moe import Qwen4ExpMegaMoeBlock

    return Qwen4ExpMegaMoeBlock


def _ihc():
    from vllm_fl.components.ihc import GatedResidual

    return GatedResidual


def _ple():
    from vllm_fl.components.ple import PLELayerFL

    return PLELayerFL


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
