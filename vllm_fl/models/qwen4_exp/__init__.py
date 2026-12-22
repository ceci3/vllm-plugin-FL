# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp configuration for devices using the FL cache layout."""


def configure_model(vllm_config):
    model_config = vllm_config.model_config
    architecture = getattr(model_config, "architecture", None)
    if architecture in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
    ):
        from .quantization import configure_bf16_cache

        configure_bf16_cache(vllm_config)
    if architecture == "Qwen4ExpForConditionalGeneration":
        from .multimodal import configure_video_loader

        configure_video_loader(model_config)
