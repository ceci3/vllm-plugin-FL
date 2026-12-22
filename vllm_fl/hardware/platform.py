# SPDX-License-Identifier: Apache-2.0
"""Select a compatible upstream worker and platform together at import time."""

from vllm_fl.utils import DeviceInfo, _env_vendor_name, get_device_control_env_var

vendor = DeviceInfo().vendor_name or _env_vendor_name()
device_control_env_var = get_device_control_env_var(vendor)
if vendor == "nvidia":
    from vllm.platforms.cuda import CudaPlatform as PlatformBase
else:
    # These devices still need FL runner and memory-management extensions.
    from .legacy_platform import LegacyPlatform as PlatformBase

__all__ = ["PlatformBase", "vendor", "device_control_env_var"]
