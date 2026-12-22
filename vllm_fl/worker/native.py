# Copyright (c) 2026 BAAI. All rights reserved.
"""FL initialization and optional tracing for upstream GPU workers."""

from vllm.v1.worker.gpu_worker import Worker

from vllm_fl.worker.runtime import _initialize_fl_runtime


class NativeWorkerFL(Worker):
    """Keep device setup, model loading and runner selection upstream."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _initialize_fl_runtime(self.rank)
        self._fl_io_dump_initialized = False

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
