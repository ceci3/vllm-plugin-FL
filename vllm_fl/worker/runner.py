# SPDX-License-Identifier: Apache-2.0
"""One upstream execution loop. A nonstandard cache owns only its block layout."""

from functools import cached_property

import torch

from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_fl.hardware.worker import cache_runtime


class ModelRunnerFL(GPUModelRunner):
    def __init__(self, vllm_config, device):
        self._cache_runtime = cache_runtime(device)
        if self._cache_runtime is not None:
            self._cache_runtime.configure(self, vllm_config)
        super().__init__(vllm_config, device)

    @cached_property
    def main_stream(self):
        if self.device.type == "cuda":
            return super().main_stream
        return torch.accelerator.current_stream(self.device)

    def initialize_kv_cache(self, *args, **kwargs):
        if self._cache_runtime is None:
            return super().initialize_kv_cache(*args, **kwargs)
        return self._cache_runtime.initialize_kv_cache(self, *args, **kwargs)

    def _init_kv_zero_meta(self):
        if self._cache_runtime is None:
            return super()._init_kv_zero_meta()
        self._cache_runtime._init_kv_zero_meta(self)

    def update_requests(self, scheduler_output):
        if self._cache_runtime is not None and scheduler_output.kv_cache_block_copies:
            return self._cache_runtime.update_requests(
                self, scheduler_output, super().update_requests
            )
        return super().update_requests(scheduler_output)

    def profile_cudagraph_memory(self):
        try:
            return super().profile_cudagraph_memory()
        finally:
            if self._cache_runtime is not None:
                self._cache_runtime.release(self)

    def shutdown(self):
        if self._cache_runtime is not None:
            self._cache_runtime.release(self)
        return super().shutdown()
