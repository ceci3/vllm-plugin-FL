# SPDX-License-Identifier: Apache-2.0
"""FL plugin entry and upstream CUDA compatibility."""

import os
import unittest
from unittest.mock import patch

import vllm_fl
from vllm_fl.hardware import detect_vendor


class TestPlatformRegistration(unittest.TestCase):
    def test_cuda_uses_shared_entry_without_empty_wheel_stubs(self):
        with (
            patch.dict(os.environ),
            patch("vllm_fl.hardware.detect_vendor", return_value="nvidia"),
            patch.object(vllm_fl, "_arm_cpu_platform", return_value=None),
            patch.object(vllm_fl, "_patch_custom_ops") as stubs,
        ):
            self.assertEqual(vllm_fl.register(), "vllm_fl.platform.PlatformFL")
            stubs.assert_not_called()

    def test_missing_gems_is_not_silently_treated_as_cuda(self):
        with (
            patch("vllm_fl.utils.DeviceInfo",
                  side_effect=ModuleNotFoundError(name="flag_gems")),
            self.assertRaises(ModuleNotFoundError),
        ):
            detect_vendor()

    def test_model_scope(self):
        with (
            patch("vllm.platforms.current_platform") as platform,
            patch.object(vllm_fl, "_register_qwen4_exp") as register,
            patch.object(vllm_fl, "_register_flagcx_connector") as connector,
            patch("vllm_fl.patches.minicpmo_audio.patch_minicpmo_audio_budget") as audio,
        ):
            platform.is_cuda.return_value = True
            vllm_fl.register_model()
            register.assert_called_once_with()
            connector.assert_called_once_with()
            audio.assert_not_called()
