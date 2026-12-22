# SPDX-License-Identifier: Apache-2.0
"""Runner selection must leave upstream sampling functions intact."""

from types import SimpleNamespace


def test_ascend_reuses_upstream_sampling():
    from vllm.v1.worker.gpu.sample import gumbel, penalties

    from vllm_fl.hardware.worker import runner_class

    temperature = gumbel.apply_temperature
    apply_penalties = penalties.apply_penalties
    runner_class(SimpleNamespace(device_type="npu"), True)
    assert gumbel.apply_temperature is temperature
    assert penalties.apply_penalties is apply_penalties
