# Copyright (c) 2026 BAAI. All rights reserved.
"""FL initialization and optional tracing for upstream GPU workers."""

from contextlib import nullcontext

from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm.v1.worker.gpu_worker import Worker

from vllm_fl.hardware import worker as hardware
from vllm_fl.worker.runtime import _initialize_fl_runtime


class WorkerFL(Worker):
    """Share upstream model loading, scheduling and execution across accelerators."""

    def __init__(self, vllm_config, local_rank, rank, *args, **kwargs):
        hardware.configure_worker(vllm_config, current_platform, rank)
        super().__init__(vllm_config, local_rank, rank, *args, **kwargs)
        self._extensions = hardware.worker_extensions(current_platform)
        if current_platform.is_out_of_tree():
            from vllm_fl.ops.custom_ops import register_oot_ops

            register_oot_ops()
        _initialize_fl_runtime(self.rank)
        self._fl_io_dump_initialized = False

    def init_device(self):
        if not hardware.needs_device_init(current_platform):
            return super().init_device()
        hardware.init_device(self)
        self._init_workspace_and_model_runner()

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            return super()._make_model_runner()
        from .runner import ModelRunnerFL

        return ModelRunnerFL(self.vllm_config, self.device)

    def _maybe_get_memory_pool_context(self, tag):
        return hardware.memory_pool_context(self.model_config, tag)

    def get_supported_kv_cache_layouts(self) -> list[str]:
        with set_current_vllm_config(self.vllm_config):
            return super().get_supported_kv_cache_layouts()

    def determine_available_memory(self):
        from vllm_fl.dispatch import warmup_cached_ops

        amd = current_platform.is_rocm()
        warmup_cached_ops(amd_compile=amd)
        budget = hardware.memory_budget(self)
        if budget is not None:
            return budget
        with set_current_vllm_config(self.vllm_config) if amd else nullcontext():
            budget = super().determine_available_memory()
        hardware.report_memory_budget(self, budget)
        return budget

    def sleep(self, level=1):
        if self._extensions is not None:
            return self._extensions.sleep(self, level)
        return super().sleep(level)

    def wake_up(self, tags=None):
        if self._extensions is not None:
            return self._extensions.wake_up(self, tags)
        return super().wake_up(tags)

    def update_config(self, overrides):
        if self._extensions is not None:
            return self._extensions.update_config(self, overrides)
        return super().update_config(overrides)

    def _ensure_io_dump_initialized(self) -> None:
        """Enable IO dumping on the first execution after model loading."""
        if self._fl_io_dump_initialized:
            return

        from vllm_fl.dispatch.io_dumper import (
            init_io_dump_from_env,
            is_dump_enabled,
            register_io_module_hooks,
        )

        init_io_dump_from_env(getattr(self.model_config, "enforce_eager", False))
        if is_dump_enabled():
            register_io_module_hooks(self.model_runner.get_model())
        self._fl_io_dump_initialized = True

    def execute_model(self, *args, **kwargs):
        self._ensure_io_dump_initialized()
        if (
            self._extensions is not None
            and self.parallel_config.pipeline_parallel_size > 1
        ):
            output = self._extensions.execute_model(self, *args, **kwargs)
        else:
            output = super().execute_model(*args, **kwargs)
        if output is not None:
            from vllm_fl.dispatch.io_dumper import advance_io_step

            advance_io_step()
        return output

    def sample_tokens(self, *args, **kwargs):
        self._ensure_io_dump_initialized()
        output = super().sample_tokens(*args, **kwargs)
        if output is not None:
            from vllm_fl.dispatch.io_dumper import advance_io_step

            advance_io_step()
        return output
