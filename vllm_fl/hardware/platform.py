# SPDX-License-Identifier: Apache-2.0
"""Select a compatible upstream worker and platform together at import time."""

from vllm_fl.utils import DeviceInfo, _env_vendor_name, get_device_control_env_var

vendor = DeviceInfo().vendor_name or _env_vendor_name()
native_worker = vendor == "nvidia"
device_control_env_var = get_device_control_env_var(vendor)
communicator = (
    "vllm_fl.distributed.cuda_flagcx_communicator.CudaFlagcxCommunicatorFL"
    if native_worker
    else None
)

if native_worker:
    from vllm.platforms.cuda import CudaPlatform as PlatformBase
else:
    # These devices still need FL runner and memory-management extensions.
    from .legacy_platform import LegacyPlatform as PlatformBase

__all__ = [
    "PlatformBase",
    "native_worker",
    "vendor",
    "communicator",
    "device_control_env_var",
]
