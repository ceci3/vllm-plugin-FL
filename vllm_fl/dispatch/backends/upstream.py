# SPDX-License-Identifier: Apache-2.0
"""Shared vLLM calls for CUDA and reference dispatch.

Import on use so other models do not require Qwen4Exp.
"""


def chunk_gated_delta_rule(native, *args, **kwargs):
    return native(*args, **kwargs)


def causal_conv1d_fn(*args, **kwargs):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn as native,
    )

    return native(*args, **kwargs)


def causal_conv1d_update(*args, **kwargs):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update as native,
    )

    return native(*args, **kwargs)


def grouped_gemma_rmsnorm(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm as native

    return native(*args, **kwargs)


def hc_gate_mix(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix as native

    return native(*args, **kwargs)


def hc_combine(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine as native

    return native(*args, **kwargs)


def hc_combine_norm(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm as native

    return native(*args, **kwargs)


def ple_gate(*args, **kwargs):
    from vllm.models.qwen4_exp.common.ops.ple import ple_gate as native

    return native(*args, **kwargs)


def qsa_prepare(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare as native

    return native(*args, **kwargs)


def qsa_store_cache_rows(*args, **kwargs):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows as native

    return native(*args, **kwargs)


COMPONENT_OPS = {
    "fl_gdn_chunk_gated_delta_rule": chunk_gated_delta_rule,
    "fl_gdn_causal_conv1d_fn": causal_conv1d_fn,
    "fl_gdn_causal_conv1d_update": causal_conv1d_update,
    "fl_ihc_grouped_norm": grouped_gemma_rmsnorm,
    "fl_ihc_gate_mix": hc_gate_mix,
    "fl_ihc_combine": hc_combine,
    "fl_ihc_combine_norm": hc_combine_norm,
    "fl_ple_gate": ple_gate,
    "fl_qsa_prepare": qsa_prepare,
    "fl_qsa_store_cache_rows": qsa_store_cache_rows,
}
