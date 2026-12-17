# SPDX-License-Identifier: Apache-2.0
"""Hardware discovery before and after vLLM selects its platform."""

from importlib.util import find_spec


def has_flag_gems() -> bool:
    return find_spec("flag_gems") is not None


def detect_vendor() -> str:
    from vllm_fl.utils import DeviceInfo

    try:
        return DeviceInfo().vendor_name
    except ModuleNotFoundError as exc:
        from vllm_fl.utils import _env_vendor_name

        # Only a missing optional package permits native CUDA discovery.
        # Never mask a broken installation or an explicit accelerator choice.
        if exc.name != "flag_gems" or _env_vendor_name() not in ("", "nvidia"):
            raise
        from vllm.platforms import cuda_platform_plugin

        if not cuda_platform_plugin():
            raise
        return "nvidia"


def platform_vendor(platform) -> str:
    """Respect FL platform identity even on devices using the CUDA API."""
    if getattr(platform, "is_cuda", None) and platform.is_cuda():
        return "nvidia"
    return getattr(platform, "vendor_name", None) or "unknown"
