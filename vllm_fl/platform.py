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
        if auto_worker:
            parallel.worker_cls = "vllm_fl.worker.worker.WorkerFL"
        from vllm_fl.scheduler import configure_scheduler

        configure_scheduler(vllm_config)
        if cls._uses_cuda_flagcx():
            parallel.disable_custom_all_reduce = True
            vllm_config.compilation_config.pass_config.fuse_allreduce_rms = False

    @classmethod
    def _uses_cuda_flagcx(cls):
        return cls._enum.name == "CUDA" and bool(os.getenv("FLAGCX_PATH"))

    @classmethod
    def get_device_communicator_cls(cls):
        if cls._uses_cuda_flagcx():
            return (
                "vllm_fl.distributed.cuda_flagcx_communicator.CudaFlagcxCommunicatorFL"
            )
        return super().get_device_communicator_cls()

    @classmethod
    def use_custom_allreduce(cls):
        if cls._uses_cuda_flagcx():
            return False
        return super().use_custom_allreduce()
