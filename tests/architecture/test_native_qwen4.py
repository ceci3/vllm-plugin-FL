# SPDX-License-Identifier: Apache-2.0
"""FL plugin entry and upstream CUDA compatibility."""

import os
import unittest
from unittest.mock import patch

import vllm_fl
from vllm_fl.hardware import detect_vendor


class TestPlatformRegistration(unittest.TestCase):
    def test_cuda_discovery_without_flag_gems(self):
        with (
            patch.dict(os.environ, GEMS_VENDOR=""),
            patch("vllm_fl.utils.DeviceInfo",
                  side_effect=ModuleNotFoundError(name="flag_gems")),
            patch("vllm.platforms.cuda_platform_plugin", return_value="cuda"),
            patch.object(vllm_fl, "_arm_cpu_platform", return_value=None),
        ):
            os.environ.pop("VLLM_WORKER_MULTIPROC_METHOD", None)
            self.assertIsNone(vllm_fl.register())
            self.assertNotIn("VLLM_WORKER_MULTIPROC_METHOD", os.environ)

    def test_explicit_target_cannot_fall_back_to_cuda(self):
        with (
            patch.dict(os.environ, GEMS_VENDOR="thead"),
            patch("vllm_fl.utils.DeviceInfo",
                  side_effect=ModuleNotFoundError(name="flag_gems")),
            self.assertRaises(ModuleNotFoundError),
        ):
            detect_vendor()

    def test_model_scope(self):
        with (
            patch("vllm.platforms.current_platform") as platform,
            patch("vllm_fl.hardware.has_flag_gems", return_value=False),
            patch.object(vllm_fl, "_register_qwen4_exp") as register,
            patch.object(vllm_fl, "_register_flagcx_connector") as connector,
            patch("vllm_fl.patches.minicpmo_audio.patch_minicpmo_audio_budget"),
        ):
            platform.is_cuda.return_value = True
            vllm_fl.register_model()
            register.assert_called_once_with()
            connector.assert_called_once_with()
