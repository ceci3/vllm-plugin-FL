# Copyright (c) 2025 BAAI. All rights reserved.

"""Contract tests for the FL adaptation of vLLM v0.28.0 GPUWorker."""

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
        worker_module, "current_platform", SimpleNamespace(device_type="npu")
    )

    def unavailable_allocator():
        raise AssertionError("Ascend must not request the CUDA allocator")

    monkeypatch.setattr(
        worker_module, "get_mem_allocator_instance", unavailable_allocator
    )
    worker = worker_module.WorkerFL.__new__(worker_module.WorkerFL)
    with worker._maybe_get_memory_pool_context(tag):
        pass


def test_sunrise_process_group_uses_pccl(monkeypatch):
    from vllm_fl.worker import worker as worker_module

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
    from vllm_fl.worker import worker as worker_module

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


def test_worker_selects_v1_or_v2_model_runner():
    import inspect

    from vllm_fl.hardware.worker import runner_class
    from vllm_fl.worker.worker import WorkerFL

    assert "runner_class" in inspect.getsource(WorkerFL.init_device)
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    assert runner_class(SimpleNamespace(device_type="cuda"), True) is GPUModelRunner


def test_legacy_runner_on_v1_build():
    from vllm.compilation import monitor

    from vllm_fl.hardware.worker import runner_class

    if not hasattr(monitor, "set_cudagraph_capturing_enabled"):
        pytest.skip("Legacy FL runner requires the V1 graph capture API")
    assert runner_class(SimpleNamespace(device_type="cuda"), False).__name__ == "ModelRunnerFL"


def test_vendor_update_config_synchronizes_worker_and_runner(monkeypatch):
    import vllm.config

    from vllm_fl.worker.iluvatar import IluvatarWorkerFL

    new_config = object()
    monkeypatch.setattr(vllm.config, "update_config", lambda old, values: new_config)
    worker = object.__new__(IluvatarWorkerFL)
    worker.vllm_config = SimpleNamespace(model_config=object())
    worker.model_runner = SimpleNamespace()
    worker.update_config({"model_config": {"dtype": "auto"}})
    assert worker.model_config is new_config
    assert worker.model_runner.model_config is new_config
    assert worker.vllm_config.model_config is new_config
    with pytest.raises(ValueError, match="not supported"):
        worker.update_config({"unsupported": {}})


def test_iluvatar_inherits_device_initialization():
    from vllm_fl.worker.iluvatar import IluvatarWorkerFL
    from vllm_fl.worker.worker import WorkerFL

    assert IluvatarWorkerFL.init_device is WorkerFL.init_device
    assert IluvatarWorkerFL.execute_model is WorkerFL.execute_model
    assert IluvatarWorkerFL.initialize_from_config is WorkerFL.initialize_from_config


@pytest.mark.parametrize("vendor", [False, True])
@pytest.mark.parametrize("v2,pooling", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("last_rank", [False, True])
def test_pooling_pipeline_state_is_consumed(
    monkeypatch, vendor, v2, pooling, last_rank
):
    import inspect
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_fl.worker import iluvatar, worker as shared

    module = shared
    cls = iluvatar.IluvatarWorkerFL if vendor else shared.WorkerFL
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
        runner.pending = v2 and pooling
        return None if last_rank else module.IntermediateTensors({})

    def pool():
        assert runner.pending
        runner.pending = False
        runner.calls += 1

    runner.execute_model, runner.pool = execute, pool
    instance = object.__new__(cls)
    instance.__dict__.update(
        model_runner=runner,
        use_v2_model_runner=v2,
        _pp_send_work=[],
        annotate_profile=lambda _: nullcontext(),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(distributed_executor_backend="mp")
        ),
    )
    # Exercise the real method without inference/profiling decorators or devices.
    method = inspect.unwrap(cls.execute_model)
    for _ in range(2):
        assert method(instance, SimpleNamespace(total_num_scheduled_tokens=1)) is None
        assert not runner.pending
    assert runner.calls == (2 if v2 and pooling else 0)
    assert group.isend_tensor_dict.call_count == (0 if last_rank else 2)
    if not last_rank:
        handles = group.isend_tensor_dict.return_value
        assert instance._pp_send_work == (handles[1:] if vendor else handles)
        handles[-1].wait.assert_called_once()
