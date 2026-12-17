# SPDX-License-Identifier: Apache-2.0
"""Use the platform already selected by vLLM for component selection."""


def platform_vendor(platform) -> str:
    vendor = getattr(platform, "vendor_name", None)
    if vendor:
        return vendor
    if platform.is_cuda():
        return "nvidia"
    raise ValueError(f"Unknown FL hardware vendor for {platform.device_type}")
