# SPDX-License-Identifier: Apache-2.0
"""Exercise runner selection without device-specific runtime patches."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    "device", ["cuda", "npu", "musa", "gcu", "txda", "xpu", "ptpu"]
)
def test_shared_runner_route(device):
    from unittest.mock import patch

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.worker.runner import ModelRunnerFL
    from vllm_fl.worker.worker import WorkerFL

    assert issubclass(WorkerFL, Worker)
    assert ModelRunnerFL.execute_model is GPUModelRunner.execute_model
    assert ModelRunnerFL.sample_tokens is GPUModelRunner.sample_tokens
    worker = object.__new__(WorkerFL)
    worker.vllm_config = SimpleNamespace(is_mm_encoder_only=False)
    worker.device = SimpleNamespace(type=device)
    with patch.object(ModelRunnerFL, "__init__", return_value=None) as init:
        assert type(worker._make_model_runner()) is ModelRunnerFL
        init.assert_called_once_with(worker.vllm_config, worker.device)


def test_scheduler_configured_before_worker_preserves_explicit_choice():
    from vllm_fl.scheduler import configure_scheduler

    scheduler = SimpleNamespace(async_scheduling=True, scheduler_cls=None)
    config = SimpleNamespace(scheduler_config=scheduler, num_speculative_tokens=1)
    configure_scheduler(config)
    assert scheduler.scheduler_cls == "vllm_fl.scheduler.AsyncSchedulerFL"
    scheduler.scheduler_cls = "custom.Scheduler"
    configure_scheduler(config)
    assert scheduler.scheduler_cls == "custom.Scheduler"


def test_ascend_metadata_preserves_scheduler_counts():
    from unittest.mock import Mock

    import numpy as np

    from vllm_fl.worker.ascend_model_state import (
        pad_query_start_loc_for_fia,
        valid_token_counts,
    )

    counts = np.array([3, 1])
    valid = valid_token_counts(["a", "b"], counts, {"a": [7, 8]})
    assert valid.tolist() == [1, 1]
    assert counts.tolist() == [3, 1]
    buf = SimpleNamespace(np=np.array([0, 2, 0, 0]), copy_to_gpu=Mock())
    assert pad_query_start_loc_for_fia(np.arange(4), 2, buf, 6, 1, 3) == 3
    assert buf.np.tolist() == [0, 2, 4, 6]
    buf.copy_to_gpu.assert_called_once()
