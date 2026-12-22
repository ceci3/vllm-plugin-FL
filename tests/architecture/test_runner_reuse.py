# SPDX-License-Identifier: Apache-2.0
"""Exercise runner selection without device-specific runtime patches."""

from types import SimpleNamespace

import pytest

from vllm_fl.hardware.worker import runner_class, use_upstream_runner


@pytest.mark.parametrize("vendor", ["nvidia", "amd", "iluvatar", "thead", "other"])
def test_cuda_compatible_workers_share_runner(vendor):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    device = SimpleNamespace(device_type="cuda", vendor_name=vendor)
    assert use_upstream_runner(SimpleNamespace(), device)
    assert runner_class(device, True) is GPUModelRunner


@pytest.mark.parametrize("device_type", ["musa", "gcu", "txda"])
def test_legacy_devices_preserve_runner_contract(device_type):
    platform = SimpleNamespace(device_type=device_type)
    assert not use_upstream_runner(SimpleNamespace(), platform)


def test_explicit_runner_choice():
    platform = SimpleNamespace(device_type="cuda")
    assert not use_upstream_runner(SimpleNamespace(use_v2_model_runner=False), platform)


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
