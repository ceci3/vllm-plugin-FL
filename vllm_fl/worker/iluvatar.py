# Copyright (c) 2026 BAAI. All rights reserved.
"""Iluvatar worker extensions, isolated from other platforms."""

import time
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.utils.mem_utils import format_gib

from vllm_fl.distributed import iluvatar_pipeline
from vllm_fl.worker.worker import (
    WorkerFL as BaseWorkerFL,
    logger,
)


class IluvatarWorkerFL(BaseWorkerFL):
    def sleep(self, level: int = 1) -> None:
        torch.accelerator.synchronize()
        free_bytes_before_sleep = torch.accelerator.get_memory_info()[0]

        # FL: vendor scale aliases need not be registered buffers. Preserve
        # calibrated values across both sleep levels alongside upstream buffers.
        from vllm.v1.kv_cache_interface import is_quantized_kv_cache

        if is_quantized_kv_cache(self.cache_config.cache_dtype):
            self._sleep_saved_kv_scales = []
            seen = set()
            for layer in self.compilation_config.static_forward_context.values():
                for attr in ("_k_scale", "k_scale", "_v_scale", "v_scale"):
                    scale = getattr(layer, attr, None)
                    if isinstance(scale, torch.Tensor) and id(scale) not in seen:
                        seen.add(id(scale))
                        self._sleep_saved_kv_scales.append((scale, scale.cpu().clone()))

        # Save the buffers before level 2 sleep
        if level == 2:
            model = self.model_runner.model
            self._sleep_saved_buffers = {
                name: buffer.cpu().clone() for name, buffer in model.named_buffers()
            }
            draft = self.get_draft_model()
            if draft is not None:
                self._sleep_saved_draft_buffers = {
                    name: buffer.cpu().clone() for name, buffer in draft.named_buffers()
                }

        self._get_sleep_mode_backend().suspend(level)

        torch.accelerator.synchronize()
        deadline = time.monotonic() + (5.0 if current_platform.is_rocm() else 0)
        while True:
            free_bytes_after_sleep, total = torch.accelerator.get_memory_info()
            freed_bytes = free_bytes_after_sleep - free_bytes_before_sleep
            if freed_bytes >= 0 or time.monotonic() >= deadline:
                break
            time.sleep(0.1)

        used_bytes = total - free_bytes_after_sleep
        assert freed_bytes >= 0, "Memory usage increased after sleeping."
        logger.info(
            "Sleep mode freed %s GiB memory, %s GiB memory is still in use.",
            format_gib(freed_bytes),
            format_gib(used_bytes),
        )

    def wake_up(self, tags: list[str] | None = None) -> None:
        self._get_sleep_mode_backend().resume(tags)

        # Restore the buffers after level 2 sleep
        wake_weights = tags is None or "weights" in tags
        if wake_weights and len(self._sleep_saved_buffers):
            model = self.model_runner.model
            for name, buffer in model.named_buffers():
                if name in self._sleep_saved_buffers:
                    buffer.data.copy_(self._sleep_saved_buffers[name].data)
            self._sleep_saved_buffers = {}

        if wake_weights and len(self._sleep_saved_draft_buffers):
            draft = self.get_draft_model()
            if draft is not None:
                for name, buffer in draft.named_buffers():
                    if name in self._sleep_saved_draft_buffers:
                        buffer.data.copy_(self._sleep_saved_draft_buffers[name].data)
            self._sleep_saved_draft_buffers = {}

        if wake_weights:
            for scale, saved in getattr(self, "_sleep_saved_kv_scales", ()):
                scale.data.copy_(saved)
            self._sleep_saved_kv_scales = []

        if tags is None or "kv_cache" in tags:
            from vllm.v1.kv_cache_interface import is_quantized_kv_cache

            if is_quantized_kv_cache(self.cache_config.cache_dtype):
                # FL: newly allocated FP8 KV memory must be initialized. Model
                # scales are buffers restored above, not reset to 1.0 here.
                for entry in self.model_runner.kv_caches:
                    if entry is None:
                        continue
                    tensors = entry if isinstance(entry, (list, tuple)) else (entry,)
                    for tensor in tensors:
                        tensor.zero_()

        torch.accelerator.synchronize()

    def update_config(self, overrides: dict[str, Any]) -> None:
        """Apply overrides to the worker, runner and shared VllmConfig."""
        from vllm.config import update_config

        allowed_config_names = {"load_config", "model_config"}
        for config_name, config_overrides in overrides.items():
            if config_name not in allowed_config_names:
                allowed = ", ".join(sorted(allowed_config_names))
                raise ValueError(
                    f"Config override '{config_name}' is not supported. "
                    f"Supported configs: {allowed}"
                )
            config = getattr(self.vllm_config, config_name)
            new_config = update_config(config, config_overrides)
            setattr(self.vllm_config, config_name, new_config)
            setattr(self.model_runner, config_name, new_config)
            setattr(self, config_name, new_config)

    def _receive_intermediate(self, group, tp_group):
        return iluvatar_pipeline.irecv_tensor_dict(group, all_gather_group=tp_group)

    def _send_intermediate(self, group, tensors, tp_group):
        handles = iluvatar_pipeline.isend_tensor_dict(
            group, tensors, all_gather_group=tp_group
        )
        # GroupCoordinator owns the metadata handle.
        return handles[1:]
