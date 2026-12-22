# SPDX-License-Identifier: Apache-2.0
"""Runner selection must leave upstream sampling functions intact."""


def test_ascend_reuses_upstream_sampling():
    from vllm.v1.worker.gpu.sample import gumbel, penalties

    temperature = gumbel.apply_temperature
    apply_penalties = penalties.apply_penalties
    from vllm_fl.worker.runner import ModelRunnerFL  # noqa: F401

    assert gumbel.apply_temperature is temperature
    assert penalties.apply_penalties is apply_penalties
