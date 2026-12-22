# Copyright (c) 2026 BAAI. All rights reserved.

"""Ascend platform and KV layout contracts."""

import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "vllm_fl"


def test_ascend_runner_uses_upstream_device_modules():
    from vllm.v1.worker.gpu import model_runner

    from vllm_fl.hardware.worker import runner_class

    before = model_runner.torch
    runner = runner_class(SimpleNamespace(device_type="npu"), True)
    assert issubclass(runner, model_runner.GPUModelRunner)
    assert model_runner.torch is before is torch


@pytest.mark.parametrize("requested", [None, "0", "1"])
def test_ascend_registration_preserves_runner_selection(monkeypatch, requested):
    tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
    register = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "register"
    )
    utils = ModuleType("vllm_fl.utils")
    utils.DeviceInfo = lambda: SimpleNamespace(vendor_name="ascend")
    monkeypatch.setitem(sys.modules, "vllm_fl.utils", utils)
    if requested is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", requested)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    namespace = {"os": os, "logger": Mock()}
    for name in (
        "_init_vendor_device",
        "_arm_cpu_platform",
        "_patch_custom_ops",
        "_patch_flash_attn_import",
        "_get_op_config",
    ):
        namespace[name] = lambda *args: None
    exec(
        compile(ast.Module(body=[register], type_ignores=[]), "register", "exec"),
        namespace,
    )
    assert namespace["register"]() == "vllm_fl.platform.PlatformFL"
    assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == requested


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("backend_fails", [False, True])
def test_kv_layout_rpc_binds_model_config_and_restores_context(hybrid, backend_fails):
    from contextlib import contextmanager

    source = ROOT / "worker/worker.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "WorkerFL"
    )
    method = next(
        node
        for node in worker.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_supported_kv_cache_layouts"
    )
    previous = object()
    active = [previous]
    config = SimpleNamespace(model_config=SimpleNamespace(is_hybrid=hybrid))

    @contextmanager
    def set_config(value):
        prior = active[0]
        active[0] = value
        try:
            yield
        finally:
            active[0] = prior

    class Base:
        def get_supported_kv_cache_layouts(self):
            assert active[0] is config
            if backend_fails:
                raise RuntimeError("backend failed")
            return ["LBNHC" if active[0].model_config.is_hybrid else "LHBNC"]

    namespace = {"Base": Base, "set_current_vllm_config": set_config}
    derived = ast.ClassDef(
        name="Worker",
        bases=[ast.Name(id="Base", ctx=ast.Load())],
        keywords=[],
        body=[method],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[derived], type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    worker = namespace["Worker"]()
    worker.vllm_config = config
    if backend_fails:
        with pytest.raises(RuntimeError, match="backend failed"):
            worker.get_supported_kv_cache_layouts()
    else:
        assert worker.get_supported_kv_cache_layouts() == [
            "LBNHC" if hybrid else "LHBNC"
        ]
    assert active[0] is previous
