# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed Qwen4Exp runtime without a model checkpoint."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_fl.models.qwen4_exp.resources import allocate_qsa_buffer, validate_qsa_buffer
from vllm_fl.resources import SharedBuffer


class TestQSAStorage(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16)
        )
        self.config = SimpleNamespace(indexer_budget=64, indexer_compress_ratio=4)

    def test_non_indexed(self):
        self.assertIsNone(allocate_qsa_buffer(None, None, enabled=False))

    def test_shared_buffer_scope(self):
        buf = allocate_qsa_buffer(self.engine, self.config, enabled=True)
        shared = SharedBuffer(buf, frozenset({1, 2}))
        self.assertIsNone(shared.for_layer(0))
        self.assertIs(shared.for_layer(1), buf)
        self.assertIs(shared.for_layer(2), buf)

    def test_packed_rows(self):
        buf = allocate_qsa_buffer(self.engine, self.config, enabled=True)
        self.assertEqual(buf.shape, (16, 68))
        validate_qsa_buffer(buf, self.engine, self.config, 1)
        for invalid in (
            None,
            buf[:15],
            buf.float(),
            buf[:, :-1].contiguous(),
            torch.empty(68, 16, dtype=torch.int32).T,
        ):
            with self.assertRaisesRegex(ValueError, "QSA layer 3"):
                validate_qsa_buffer(invalid, self.engine, self.config, 3)


class TestOpSelection(unittest.TestCase):
    def test_policy_changes_provider_without_rebinding_layers(self):
        from vllm_fl.dispatch import OpManager, with_preference
        from vllm_fl.dispatch import qwen4

        manager = OpManager()
        name = "fl_qwen4_hc_gate_mix"
        with (
            patch("vllm_fl.dispatch.builtin_ops.register_builtins", qwen4.register_builtins),
            patch.object(qwen4, "find_spec", return_value=object()),
            with_preference("flagos"),
        ):
            self.assertEqual(manager.get_selected_impl_id(name), "flagos.qwen4")
            with with_preference("reference"):
                self.assertEqual(manager.get_selected_impl_id(name), "upstream.vllm")
            self.assertEqual(manager.get_selected_impl_id(name), "flagos.qwen4")


class TestFakeKernels(unittest.TestCase):
    def test_meta_shapes(self):
        from vllm_fl.models.qwen4_exp import ops

        x = torch.empty((3, 256), device="meta", dtype=torch.bfloat16)
        weights = x[0]
        gates = x[:, :4]
        mixed = ops.hc_gate_mix(x, gates, 4)
        self.assertEqual(mixed.shape, (3, 64))
        outputs = [
            ops.grouped_gemma_rmsnorm(x, weights, 1e-6, 4),
            ops.hc_combine(x, mixed, None, 4),
            *ops.hc_combine_norm(x, mixed, gates, weights, 1e-6, 4),
            *ops.ple_gate(x, mixed, x, weights, weights, weights, 1e-6),
        ]
        self.assertEqual(len(outputs), 6)
        for result in outputs:
            self.assertEqual(result.shape, x.shape)
            self.assertEqual(result.dtype, x.dtype)
            self.assertEqual(result.device, x.device)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestQwen4ExpCUDA(unittest.TestCase):
    def test_ihc_combine(self):
        from vllm_fl.models.qwen4_exp.ops import hc_combine

        groups, width = 4, 1024
        generator = torch.Generator(device="cuda").manual_seed(17)
        for tokens in (1, 32):
            def rand(*shape):
                return torch.randn(
                    *shape, generator=generator, device="cuda", dtype=torch.bfloat16
                )

            residual = rand(tokens, groups * width)
            block = rand(tokens, width)
            for logits in (None, rand(tokens, groups)):
                expected = block.float()[:, None, :]
                if logits is not None:
                    gate = 2 * (logits.float() / groups).sigmoid()
                    expected = expected * gate[:, :, None]
                expected = residual.float().view(tokens, groups, width) + expected
                actual = hc_combine(residual, block, logits, groups)
                torch.testing.assert_close(
                    actual, expected.flatten(1).bfloat16(), atol=0.016, rtol=0.008
                )
