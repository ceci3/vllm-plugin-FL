# SPDX-License-Identifier: Apache-2.0
"""Cached operators must be prepared even when a fixed budget skips profiling."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("device", ["txda", "cuda", "npu", "xpu"])
def test_warmup_before_memory_budget(device):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.hardware import worker as hardware
    from vllm_fl.worker.worker import WorkerFL

    worker = object.__new__(WorkerFL)
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=123)
    events = []
    with (
        patch.object(hardware, "current_platform", SimpleNamespace(device_type=device)),
        patch(
            "vllm_fl.dispatch.warmup_cached_ops",
            side_effect=lambda **kw: events.append("ops"),
        ),
        patch.object(
            Worker,
            "determine_available_memory",
            side_effect=lambda: events.append("profile") or 456,
        ),
    ):
        assert worker.determine_available_memory() == (123 if device == "txda" else 456)
    assert events == (["ops"] if device == "txda" else ["ops", "profile"])
    assert WorkerFL.compile_or_warm_up_model is Worker.compile_or_warm_up_model
