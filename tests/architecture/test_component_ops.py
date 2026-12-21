# SPDX-License-Identifier: Apache-2.0
"""Compare the FL component call sites with their upstream CUDA providers."""

import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires CUDA")
class TestComponentOps(unittest.TestCase):
    def test_gdn_state(self):
        from vllm_fl.dispatch import with_preference
        from vllm_fl.dispatch.bindings import causal_conv1d_fn, causal_conv1d_update

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        x, step, weight = rand(7, 128), rand(2, 128), rand(128, 4) * 0.25
        initial = rand(4, 3, 128).transpose(1, 2)
        slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
        starts = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32)
        mask = torch.tensor([False, True], device="cuda")

        def run(policy):
            state = initial.clone()
            with with_preference(policy):
                y = causal_conv1d_fn(
                    x.T,
                    weight,
                    None,
                    conv_states=state,
                    query_start_loc=starts,
                    cache_indices=slots,
                    has_initial_state=mask,
                    activation="silu",
                )
                prefill = state.clone()
                buf = step.clone()
                z = causal_conv1d_update(
                    buf, state, weight, None, "silu", conv_state_indices=slots
                )
                self.assertEqual(buf.data_ptr(), z.data_ptr())
                return y, prefill, z, state

        # Match FlagGems BF16 reduction tolerance, but require bitwise state.
        eps = 2 * torch.finfo(x.dtype).eps
        for i, (actual, expected) in enumerate(zip(run("flagos"), run("reference"))):
            tol = 0 if i % 2 else eps
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    def test_moe(self):
        from vllm_fl.dispatch import resolve_op, with_preference

        x = torch.randn(17, 2, 128, device="cuda", dtype=torch.bfloat16)
        logits = torch.rand(17, 8, device="cuda") + torch.arange(8, device="cuda")
        for policy in ("flagos", "vendor"):
            with with_preference(policy):
                out = torch.empty_like(x[:, 0])
                resolve_op("moe_sum")(x, out)
                torch.testing.assert_close(out, x.sum(dim=1))
                weights = torch.empty(17, 2, device="cuda")
                ids = torch.empty_like(weights, dtype=torch.int32)
                rows = torch.empty_like(ids)
                resolve_op("topk_softmax")(weights, ids, rows, logits, True)
                values, indices = logits.topk(2, dim=1)
                torch.testing.assert_close(weights, values.softmax(dim=1))
                torch.testing.assert_close(ids.long(), indices)
                torch.testing.assert_close(
                    rows,
                    torch.arange(34, device="cuda", dtype=torch.int32).view(2, 17).T,
                )

    def test_per_op_order_and_input_constraints(self):
        from vllm_fl.dispatch import (
            SelectionPolicy,
            get_default_manager,
            policy_context,
        )
        from vllm_fl.dispatch.bindings import store_cache_rows

        policy = SelectionPolicy.from_dict(
            prefer="vendor",
            per_op_order={"fl_qwen4_qsa_store_cache_rows": ["flagos"]},
        )
        manager = get_default_manager()
        with policy_context(policy):
            self.assertEqual(
                manager.get_selected_impl_id("fl_qwen4_qsa_store_cache_rows"),
                "flagos.qwen4",
            )
            self.assertEqual(manager.get_selected_impl_id("moe_sum"), "vendor.cuda")
            # A policy that excludes native providers must not write an
            # unsupported cache, even when the global preference is vendor.
            cache = torch.zeros(2, device="cuda", dtype=torch.float32)
            with self.assertRaisesRegex(RuntimeError, "requires a native provider"):
                store_cache_rows(cache, None, None)
            self.assertFalse(cache.any())

    def test_unsupported_inputs_stay_native(self):
        from importlib import import_module

        from vllm.model_executor.layers.mamba.ops import causal_conv1d as conv

        from vllm_fl.dispatch import bindings as b

        prep = import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")

        x = torch.empty(2, 4, device="cuda", dtype=torch.bfloat16)
        with (
            patch.object(b, "resolve_op", side_effect=AssertionError),
            patch.object(prep, "qsa_prepare") as prepare,
            patch.object(conv, "causal_conv1d_update") as update,
            patch.object(b.router, "get_moe_padding_mask", return_value=x),
            patch.object(b.router, "vllm_topk_softmax") as topk,
            patch.object(b.TritonExperts, "moe_sum") as reduce,
        ):
            b.qsa_prepare(main_kv_cache=x.view(torch.float8_e4m3fn), main_qkv=x)
            b.causal_conv1d_update(x, x, x, num_accepted_tokens=x)
            b.topk_softmax(x, x, x, x)
            b.Qwen4TritonExperts.moe_sum(
                object.__new__(b.Qwen4TritonExperts), x, x, x, x
            )
            for original in (prepare, update, topk, reduce):
                original.assert_called_once()

    def test_qsa_cache_rows_and_policy(self):
        from vllm_fl.dispatch import get_default_manager, with_preference
        from vllm_fl.dispatch.bindings import store_cache_rows

        manager = get_default_manager()
        cache = torch.zeros(3, 4, 1, 128, device="cuda", dtype=torch.bfloat16)
        rows = torch.randn(3, 128, device="cuda", dtype=cache.dtype)
        slots = torch.tensor([7, -1, 4], device="cuda")
        expected = cache.clone()
        expected[1, 3, 0] = rows[0]
        expected[1, 0, 0] = rows[2]
        for policy, provider in (("flagos", "flagos.qwen4"), ("vendor", "vendor.cuda")):
            with with_preference(policy):
                for op in (
                    "grouped_norm",
                    "hc_gate_mix",
                    "hc_combine",
                    "hc_combine_norm",
                    "ple_gate",
                    "qsa_prepare",
                    "qsa_store_cache_rows",
                    "causal_conv1d_fn",
                    "causal_conv1d_update",
                ):
                    self.assertEqual(
                        manager.get_selected_impl_id("fl_qwen4_" + op), provider
                    )
                actual = cache.clone()
                store_cache_rows(actual, slots, rows)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
