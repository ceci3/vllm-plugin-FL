# Copyright (c) 2026 BAAI. All rights reserved.

"""NVIDIA worker/platform contracts for the native vLLM CUDA wheel."""

import pytest

from tests.utils.device_utils import get_backend

pytestmark = pytest.mark.skipif(
    get_backend() != "nvidia", reason="NVIDIA-specific test"
)


def test_nvidia_uses_fl_platform_with_cuda_base():
    from vllm.platforms import current_platform
    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.dispatch.backends.vendor.cuda.cuda import CudaBackend
    from vllm_fl.dispatch.config.utils import get_platform_name
    from vllm_fl.platform import PlatformFL

    assert type(current_platform) is PlatformFL
    assert isinstance(current_platform, CudaPlatform)
    assert current_platform.is_cuda()
    assert not current_platform.is_out_of_tree()
    assert get_platform_name() == "nvidia"
    assert CudaBackend().is_available()


def test_flagcx_routes_collectives_through_fl(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setenv("FLAGCX_PATH", "/workspace/FlagCX")
    assert current_platform.dist_backend == "nccl"
    assert not current_platform.use_custom_allreduce()
    assert current_platform.get_device_communicator_cls().endswith(
        ".CudaFlagcxCommunicatorFL"
    )


def test_native_worker_delegates_to_target_version_gpu_worker():
    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.worker.worker import WorkerFL

    assert issubclass(WorkerFL, NativeGPUWorker)
    assert WorkerFL.load_model is NativeGPUWorker.load_model


def test_native_worker_initializes_io_dump_once_after_model_load():
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    from vllm_fl.worker.worker import WorkerFL

    worker = object.__new__(WorkerFL)
    worker._fl_io_dump_initialized = False
    worker.model_config = SimpleNamespace(enforce_eager=True)
    model = object()
    worker.model_runner = SimpleNamespace(get_model=Mock(return_value=model))

    with (
        patch("vllm_fl.dispatch.io_dumper.init_io_dump_from_env") as init_io_dump,
        patch("vllm_fl.dispatch.io_dumper.is_dump_enabled", return_value=True),
        patch("vllm_fl.dispatch.io_dumper.register_io_module_hooks") as register_hooks,
    ):
        worker._ensure_io_dump_initialized()
        worker._ensure_io_dump_initialized()

    init_io_dump.assert_called_once_with(True)
    assert not hasattr(worker.model_runner, "execute_model")
    register_hooks.assert_called_once_with(model)


def test_native_worker_import_does_not_load_legacy_worker():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class RejectLegacyWorker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in {
                    "vllm_fl.worker.model_runner",
                }:
                    raise AssertionError(f"NVIDIA imported legacy module: {fullname}")
                return None

        sys.meta_path.insert(0, RejectLegacyWorker())
        from vllm_fl.worker.worker import WorkerFL
        from vllm.v1.worker.gpu_worker import Worker
        assert issubclass(WorkerFL, Worker)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_worker_inherits_device_and_runner_setup():
    from unittest.mock import patch

    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.worker.worker import WorkerFL

    with patch.object(Worker, "init_device") as init:
        object.__new__(WorkerFL).init_device()
    init.assert_called_once_with()
    assert WorkerFL.load_model is Worker.load_model
