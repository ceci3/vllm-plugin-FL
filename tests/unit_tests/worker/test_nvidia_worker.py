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


def test_nvidia_worker_delegates_to_target_version_gpu_worker():
    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    assert issubclass(NvidiaWorkerFL, NativeGPUWorker)
    assert NvidiaWorkerFL.load_model is NativeGPUWorker.load_model


def test_native_runner_io_bridge_replaces_only_inference_mode():
    import torch

    from vllm_fl.dispatch.io_common import set_io_active
    from vllm_fl.worker.nvidia_worker import _install_native_runner_io_methods

    class NativeRunner:
        @torch.inference_mode()
        def execute_model(self):
            return torch.is_inference_mode_enabled(), torch.is_grad_enabled()

        @torch.inference_mode()
        def sample_tokens(self):
            return torch.is_inference_mode_enabled(), torch.is_grad_enabled()

    runner = NativeRunner()
    _install_native_runner_io_methods(runner)

    try:
        set_io_active(True)
        assert runner.execute_model() == (False, False)
        assert runner.sample_tokens() == (False, False)

        set_io_active(False)
        assert runner.execute_model() == (True, False)
    finally:
        set_io_active(False)


def test_nvidia_worker_initializes_io_dump_once_after_model_load():
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)
    worker._fl_io_dump_initialized = False
    worker.model_config = SimpleNamespace(enforce_eager=True)
    model = object()
    worker.model_runner = SimpleNamespace(get_model=Mock(return_value=model))

    with (
        patch("vllm_fl.dispatch.io_dumper.init_io_dump_from_env") as init_io_dump,
        patch("vllm_fl.dispatch.io_dumper.is_dump_enabled", return_value=True),
        patch("vllm_fl.dispatch.io_dumper.register_io_module_hooks") as register_hooks,
        patch(
            "vllm_fl.worker.nvidia_worker._install_native_runner_io_methods"
        ) as install_methods,
    ):
        worker._ensure_io_dump_initialized()
        worker._ensure_io_dump_initialized()

    init_io_dump.assert_called_once_with(True)
    install_methods.assert_called_once_with(worker.model_runner)
    register_hooks.assert_called_once_with(model)


def test_nvidia_worker_import_does_not_load_legacy_worker():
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
                    "vllm_fl.worker.worker",
                    "vllm_fl.worker.model_runner",
                }:
                    raise AssertionError(f"NVIDIA imported legacy module: {fullname}")
                return None

        sys.meta_path.insert(0, RejectLegacyWorker())
        from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL
        from vllm.v1.worker.gpu_worker import Worker
        assert issubclass(NvidiaWorkerFL, Worker)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("use_v2", [False, True])
def test_qsa_patch_runs_after_native_device_selection(monkeypatch, use_v2):
    from types import SimpleNamespace

    import torch

    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.patches import qsa_cache_hint
    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)
    worker.use_v2_model_runner = use_v2
    worker.local_rank = 0
    worker.model_config = SimpleNamespace(
        architecture="Qwen4ExpForConditionalGeneration"
    )
    runner = object()
    calls = []

    def native_init(actual_worker):
        assert actual_worker is worker
        assert actual_worker.use_v2_model_runner is use_v2
        calls.append("native")
        actual_worker.local_rank = 3
        actual_worker.device = torch.device("cuda:3")
        actual_worker.model_runner = runner

    def install(config, device):
        assert calls == ["native"]
        assert config is worker.model_config
        assert device == torch.device("cuda:3")
        assert worker.model_runner is runner
        calls.append("qsa")
        return True

    monkeypatch.setattr(NativeGPUWorker, "init_device", native_init)
    monkeypatch.setattr(qsa_cache_hint, "patch_qsa_cache_hint", install)
    worker.init_device()
    assert calls == ["native", "qsa"]
    assert worker.use_v2_model_runner is use_v2
    assert worker.model_runner is runner
    assert NvidiaWorkerFL.load_model is NativeGPUWorker.load_model


def test_qsa_patch_does_not_run_after_native_device_failure(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.patches import qsa_cache_hint
    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)

    def fail(_worker):
        raise RuntimeError("native device unavailable")

    install = Mock()
    monkeypatch.setattr(NativeGPUWorker, "init_device", fail)
    monkeypatch.setattr(qsa_cache_hint, "patch_qsa_cache_hint", install)
    with pytest.raises(RuntimeError, match="native device unavailable"):
        worker.init_device()
    install.assert_not_called()
