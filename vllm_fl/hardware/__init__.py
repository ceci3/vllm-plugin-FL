# SPDX-License-Identifier: Apache-2.0
"""Hardware discovery before and after vLLM selects its platform."""


def detect_vendor() -> str:
    from vllm_fl.utils import DeviceInfo

    return DeviceInfo().vendor_name


def platform_vendor(platform) -> str:
    """Respect FL platform identity even on devices using the CUDA API."""
    if getattr(platform, "is_cuda", None) and platform.is_cuda():
        return "nvidia"
    return getattr(platform, "vendor_name", None) or "unknown"


def requires_aligned_state() -> bool:
    """T-Head requires aligned state views and a distinct index cache layout."""
    from vllm.platforms import current_platform

    return getattr(current_platform, "vendor_name", None) == "thead"
