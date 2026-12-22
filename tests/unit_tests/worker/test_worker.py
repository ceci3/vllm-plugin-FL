# Copyright (c) 2025 BAAI. All rights reserved.

"""Contract tests for the FL adaptation of the upstream GPU worker."""

from types import SimpleNamespace

import pytest


def has_vllm_worker() -> bool:
    try:
        from vllm_fl.worker.worker import WorkerFL  # noqa: F401

        return True
    except (ImportError, AttributeError):
        return False


pytestmark = pytest.mark.skipif(
    not has_vllm_worker(), reason="vllm_fl.worker.worker is unavailable"
)


@pytest.mark.parametrize("tag", ["weights", "kv_cache"])
def test_ascend_does_not_request_cuda_memory_pool(monkeypatch, tag):
    from types import SimpleNamespace

    from vllm_fl.worker import worker as worker_module

    monkeypatch.setattr(
        worker_module.hardware, "current_platform", SimpleNamespace(device_type="npu")
    )

    worker = worker_module.WorkerFL.__new__(worker_module.WorkerFL)
    worker.model_config = SimpleNamespace(enable_sleep_mode=False)
    with worker._maybe_get_memory_pool_context(tag):
        pass


def test_sunrise_process_group_uses_pccl(monkeypatch):
    from vllm_fl.hardware import worker as worker_module

    monkeypatch.setattr(worker_module.current_platform, "device_type", "ptpu")

    assert worker_module._normalize_process_group_backend("flagcx") == "pccl"
    assert worker_module._normalize_process_group_backend("nccl") == "pccl"
    assert worker_module._normalize_process_group_backend("gloo") == "gloo"


@pytest.mark.parametrize("vendor", ["amd", "iluvatar", "thead", "ascend"])
def test_unmapped_buffers_use_platform_capability(vendor):
    from vllm_fl.hardware.legacy_platform import LegacyPlatform

    class Device(LegacyPlatform):
        vendor_name = vendor

    assert not Device.is_pin_memory_available()


@pytest.mark.parametrize(
    "device_type,flagcx_backend",
    [
        ("npu", "hccl"),
        ("cuda", "flagcx"),
        ("musa", "flagcx"),
        ("maca", "flagcx"),
        ("cpu", "flagcx"),
    ],
)
@pytest.mark.parametrize("backend", ["flagcx", "nccl", "pccl", "hccl", "gloo"])
def test_sunrise_process_group_mapping_is_ptpu_only(
    monkeypatch, device_type, flagcx_backend, backend
):
    from vllm_fl.hardware import worker as worker_module

    monkeypatch.setattr(worker_module.current_platform, "device_type", device_type)

    # Preserve Ascend's own native process group when TP collectives use FlagCX.
    expected = flagcx_backend if backend == "flagcx" else backend
    assert worker_module._normalize_process_group_backend(backend) == expected


def test_worker_keeps_target_lifecycle_contract():
    from vllm_fl.worker.worker import WorkerFL

    required_methods = {
        "sleep",
        "wake_up",
        "checkpoint_prepare",
        "checkpoint_restore",
        "init_weight_transfer_engine",
        "start_weight_update",
        "start_draft_weight_update",
        "update_weights",
        "finish_weight_update",
        "elastic_ep_execute",
        "shutdown",
    }

    missing = sorted(name for name in required_methods if not hasattr(WorkerFL, name))
    assert not missing, f"WorkerFL is missing v0.28.0 methods: {missing}"


def test_vendor_update_config_synchronizes_worker_and_runner(monkeypatch):
    import vllm.config

    from vllm_fl.hardware import iluvatar
    from vllm_fl.worker.worker import WorkerFL

    new_config = object()
    monkeypatch.setattr(vllm.config, "update_config", lambda old, values: new_config)
    worker = object.__new__(WorkerFL)
    worker._extensions = iluvatar
    worker.vllm_config = SimpleNamespace(model_config=object())
    worker.model_runner = SimpleNamespace()
    worker.update_config({"model_config": {"dtype": "auto"}})
    assert worker.model_config is new_config
    assert worker.model_runner.model_config is new_config
    assert worker.vllm_config.model_config is new_config
    with pytest.raises(ValueError, match="not supported"):
        worker.update_config({"unsupported": {}})


@pytest.mark.parametrize("pooling", [True, False])
@pytest.mark.parametrize("last_rank", [False, True])
def test_pooling_pipeline_state_is_consumed(monkeypatch, pooling, last_rank):
    import inspect
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_fl.hardware import iluvatar as module
    from vllm_fl.worker.worker import WorkerFL as cls

    group = SimpleNamespace(
        is_first_rank=True,
        is_last_rank=last_rank,
        device_communicator=None,
        isend_tensor_dict=Mock(return_value=[Mock(), Mock()]),
    )
    monkeypatch.setattr(module, "get_pp_group", lambda: group)
    monkeypatch.setattr(module, "get_tp_group", lambda: None)
    runner = SimpleNamespace(is_pooling_model=pooling, pending=False, calls=0)

    def execute(*args):
        assert not runner.pending
        runner.pending = pooling
        return None if last_rank else module.IntermediateTensors({})

    def pool():
        assert runner.pending
        runner.pending = False
        runner.calls += 1

    runner.execute_model, runner.pool = execute, pool
    instance = object.__new__(cls)
    instance.__dict__.update(
        model_runner=runner,
        _pp_send_work=[],
        annotate_profile=lambda _: nullcontext(),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(distributed_executor_backend="mp")
        ),
    )
    # Exercise the real method without inference/profiling decorators or devices.
    method = inspect.unwrap(module.execute_model)
    for _ in range(2):
        assert method(instance, SimpleNamespace(total_num_scheduled_tokens=1)) is None
        assert not runner.pending
    assert runner.calls == (2 if pooling else 0)
    assert group.isend_tensor_dict.call_count == (0 if last_rank else 2)
    if not last_rank:
        handles = group.isend_tensor_dict.return_value
        assert instance._pp_send_work == handles[1:]
        handles[-1].wait.assert_called_once()
