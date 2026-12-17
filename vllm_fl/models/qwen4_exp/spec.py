# SPDX-License-Identifier: Apache-2.0
"""Translate checkpoint conventions without importing vLLM or device code."""

from vllm_fl.components.layers import LayerSpec


def layer_spec(
    config, index: int, layer_type: str, qsa_types, *, mega_moe: bool = False
) -> LayerSpec:
    # MTP supplies its own layer type outside the text layer_types array.
    if layer_type == "linear_attention":
        attention = "gdn"
    elif layer_type in qsa_types:
        indexed = getattr(config, "indexer_n_heads", None) is not None
        attention = "qsa" if indexed else "gqa"
    else:
        raise ValueError(f"Invalid layer_type {layer_type} at layer {index}")

    # PLE weight keys use a dense ordinal over sorted one-based layer IDs.
    ids = sorted(set(config.ple_layer_ids))
    return LayerSpec(
        index=index,
        attention=attention,
        ffn="mega_moe" if mega_moe else "moe",
        hc="ihc",
        ple_index=ids.index(index + 1) if index + 1 in ids else None,
    )
