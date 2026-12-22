# SPDX-License-Identifier: Apache-2.0
"""Runner selection for devices that still require FL worker initialization."""

import os


def use_upstream_runner(config, platform):
    # Recent wheels no longer expose the old V1/V2 toggle.
    return getattr(
        config,
        "use_v2_model_runner",
        platform.device_type not in {"musa", "gcu", "txda"},
    )


def runner_class(platform, use_v2):
    if not use_v2:
        from vllm_fl.worker.model_runner import ModelRunnerFL

        return ModelRunnerFL
    if platform.device_type == "npu":
        from vllm_fl.worker.ascend_runner import GPUModelRunnerFLV2

        return GPUModelRunnerFLV2

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    return GPUModelRunner


def _is_hybrid_kv_model(vllm_config) -> bool:
    """Whether the model mixes linear-attention layers with full attention.

    Kunlunxin stores the attention KV cache of such models (Qwen3-Next /
    Qwen3.5 / Qwen3.6) in the fused ``[2, blocks, ...]`` layout that only the
    fused paged write path fills correctly.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "mamba_cache_mode", "none") in ("align", "all"):
        return True
    model_config = getattr(vllm_config, "model_config", None)
    try:
        if getattr(model_config, "is_hybrid", False):
            return True
    except Exception:
        # Some model configs cannot resolve is_hybrid before initialization.
        # Fall back to inspecting the Hugging Face layer types below.
        pass
    hf_config = getattr(model_config, "hf_text_config", None)
    layer_types = getattr(hf_config, "layer_types", None) or ()
    return any(layer_type != "full_attention" for layer_type in layer_types)


def configure_worker(config, platform):
    # Split writes use the wrong KV block on Kunlunxin hybrid models.
    if platform.vendor_name == "kunlunxin" and _is_hybrid_kv_model(config):
        os.environ.setdefault("USE_RESHAPE_AND_CACHE_FLASH", "1")
