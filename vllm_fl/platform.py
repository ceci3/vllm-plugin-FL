# SPDX-License-Identifier: Apache-2.0
"""One FL entry point. Keep upstream platform defaults where supported."""

import os

from vllm_fl.hardware import platform as hardware


class PlatformFL(hardware.PlatformBase):
    vendor_name = hardware.vendor
    device_control_env_var = hardware.device_control_env_var

    @classmethod
    def check_and_update_config(cls, vllm_config):
        parallel = vllm_config.parallel_config
        auto_worker = parallel.worker_cls == "auto"
        super().check_and_update_config(vllm_config)
        if not hardware.native_worker:
            return
        if auto_worker:
            parallel.worker_cls = "vllm_fl.worker.native.NativeWorkerFL"
        if os.getenv("FLAGCX_PATH"):
            parallel.disable_custom_all_reduce = True
            vllm_config.compilation_config.pass_config.fuse_allreduce_rms = False

    @classmethod
    def get_device_communicator_cls(cls):
        if hardware.native_worker and os.getenv("FLAGCX_PATH"):
            return hardware.communicator
        return super().get_device_communicator_cls()

    @classmethod
    def use_custom_allreduce(cls):
        if hardware.native_worker and os.getenv("FLAGCX_PATH"):
            return False
        return super().use_custom_allreduce()
