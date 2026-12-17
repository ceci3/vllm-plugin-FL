# SPDX-License-Identifier: Apache-2.0
"""Check that native CUDA registration does not initialize other FL backends."""

import os
import unittest
from unittest.mock import patch

import vllm_fl


class TestNativeRegistration(unittest.TestCase):
    @patch.dict(os.environ, VLLM_FL_NATIVE_QWEN4="1")
    def test_reuse_platform(self):
        with patch.object(vllm_fl, "_init_vendor_device") as init:
            self.assertIsNone(vllm_fl.register())
            init.assert_not_called()

    @patch.dict(os.environ, VLLM_FL_NATIVE_QWEN4="1")
    def test_model_scope(self):
        with (
            patch("vllm.platforms.current_platform") as platform,
            patch.object(vllm_fl, "_register_qwen4_exp") as register,
            patch.object(vllm_fl, "_register_flagcx_connector") as connector,
        ):
            platform.is_cuda.return_value = False
            with self.assertRaisesRegex(RuntimeError, "native NVIDIA CUDA"):
                vllm_fl.register_model()
            register.assert_not_called()
            platform.is_cuda.return_value = True
            vllm_fl.register_model()
            register.assert_called_once_with()
            connector.assert_not_called()
