# SPDX-License-Identifier: Apache-2.0
"""Compare the FL component call sites with their upstream CUDA providers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires CUDA")
class TestComponentOps(unittest.TestCase):
    def test_vendor_default_allows_one_flaggems_kernel(self):
        import os

        from vllm_fl.dispatch import OpManager, policy_context
        from vllm_fl.dispatch.policy import policy_from_env

        name = "fl_ihc_gate_mix"
        x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
        logits = torch.randn_like(x)
        env = {
            "USE_FLAGGEMS": "1",
            "VLLM_FL_PREFER": "vendor",
            "VLLM_FL_PER_OP": f"{name}=flagos|vendor",
        }
        with patch.dict(os.environ, env), policy_context(policy_from_env()):
            manager = OpManager()
            self.assertEqual(manager.get_selected_impl_id("fl_ple_gate"), "vendor.cuda")
            self.assertEqual(
                manager.get_selected_impl_id(name, x, logits, 4), "flagos.ihc"
            )
            actual = manager.call_once(name, x, logits, 4)
            self.assertEqual(manager._called_ops[name], "flagos.ihc")
            with patch.dict(os.environ, {"USE_FLAGGEMS": "0"}):
                native = OpManager()
                self.assertEqual(native.get_selected_impl_id(name), "vendor.cuda")
                expected = native.call_once(name, x, logits, 4)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
            with patch.dict(os.environ, {"VLLM_FL_FLAGOS_BLACKLIST": name}):
                self.assertEqual(OpManager().get_selected_impl_id(name), "vendor.cuda")

    def test_shared_ple_gate(self):
        from vllm_fl.components import ops
        from vllm_fl.dispatch import get_default_manager, with_preference

        # No model config or model construction is needed for either provider.
        generator = torch.Generator(device="cuda").manual_seed(17)

        def rand(*shape):
            return torch.randn(
                *shape, generator=generator, device="cuda", dtype=torch.bfloat16
            )

        # Match the strided views produced by PLE's fused KV projection.
        key, value = rand(8, 2560).split([2048, 512], dim=-1)
        args = (
            key,
            value,
            rand(8, 2048),
            rand(2048),
            rand(2048),
            rand(2048),
            1e-6,
        )
        manager = get_default_manager()
        with with_preference("vendor"):
            expected = ops.ple_gate(*args)
            self.assertEqual(manager._called_ops["fl_ple_gate"], "vendor.cuda")
        with with_preference("flagos"):
            actual = ops.ple_gate(*args)
            self.assertEqual(manager._called_ops["fl_ple_gate"], "flagos.ple")
        for output, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(output, reference, atol=0.016, rtol=0.016)

    def test_chunk_output_and_recurrent_state(self):
        from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule

        from vllm_fl.components import ops
        from vllm_fl.dispatch import get_default_manager, with_preference

        def rand(*shape):
            return torch.randn(*shape, device="cuda")

        shape = (1, 72, 2, 128)
        batch = dict(
            q=torch.nn.functional.normalize(rand(*shape), dim=-1).bfloat16(),
            k=torch.nn.functional.normalize(rand(*shape), dim=-1).bfloat16(),
            v=rand(*shape).bfloat16(),
            g=-torch.rand(*shape[:-1], device="cuda") * 0.1,
            beta=rand(*shape[:-1]).sigmoid(),
            initial_state=rand(2, 2, 128, 128) * 0.1,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, 65, 72], device="cuda", dtype=torch.int32),
            use_qk_l2norm_in_kernel=False,
        )
        manager = get_default_manager()
        name = "fl_gdn_chunk_gated_delta_rule"
        with with_preference("vendor"):
            expected = ops.chunk_gated_delta_rule(chunk_gated_delta_rule, **batch)
            self.assertEqual(manager._called_ops[name], "vendor.cuda")
        with with_preference("flagos"):
            actual = ops.chunk_gated_delta_rule(chunk_gated_delta_rule, **batch)
            self.assertEqual(manager._called_ops[name], "flagos.gdn")
            batch["use_qk_l2norm_in_kernel"] = True
            self.assertEqual(
                manager.get_selected_impl_id(name, chunk_gated_delta_rule, **batch),
                "vendor.cuda",
            )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=0.03, atol=0.01)

    def test_gdn_prefill_writes_only_prefill_rows(self):
        from vllm_fl.components.gdn import GDNFL

        def zeros(*shape):
            return torch.zeros(*shape, device="cuda", dtype=torch.bfloat16)

        # Use a known checkpoint result to isolate the shared output-buffer contract.
        out = zeros(4, 2, 128)
        state = zeros(1, 2, 128, 128).float()
        layer = SimpleNamespace(
            gdn_prefill_backend="triton",
            A_log=zeros(2).float(),
            dt_bias=zeros(2),
            num_k_heads=2,
            tp_size=1,
            head_k_dim=128,
            head_v_dim=128,
            beta_scale=1.0,
            kv_cache=(None, state),
            use_replayssm=False,
            _forward_triton_prefill_with_checkpoints=lambda *a, **kw: (
                torch.ones_like(out[None, 1:]),
                torch.ones_like(state),
            ),
        )
        metadata = SimpleNamespace(
            prefill_state_indices=torch.tensor([0], device="cuda"),
            checkpoint=object(),
        )
        GDNFL._prefill_rows(
            layer,
            zeros(3, 768),
            zeros(3, 2),
            zeros(3, 2),
            out[1:],
            metadata,
            None,
            None,
        )
        self.assertTrue((out[0] == 0).all())
        self.assertTrue((out[1:] == 1).all())
        self.assertTrue((state == 1).all())

    def test_packed_decode_fp32_beta_and_padded_state(self):
        from vllm_fl.components.ops import packed_decode
        from vllm_fl.dispatch.backends.gdn_packed import packed_decode as corrected

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        b, heads, width = 2, 2, 128
        args = dict(
            mixed_qkv=rand(b, 3 * heads * width),
            a=rand(b, heads), b=rand(b, heads),
            A_log=torch.zeros(heads, device="cuda"),
            dt_bias=torch.zeros(heads, device="cuda"),
            scale=width ** -0.5,
            ssm_state_indices=torch.tensor([1, 3], device="cuda", dtype=torch.int32),
            use_qk_l2norm_in_kernel=True,
        )
        initial = torch.randn(4, heads * width**2 + 16, device="cuda") * 0.1

        def run(fn):
            storage = initial.clone()
            state = storage[:, :-16].view(4, heads, width, width)
            out = rand(b, 1, heads, width)
            for _ in range(3):
                fn(**args, initial_state=state, out=out)
            torch.testing.assert_close(storage[[0, 2]], initial[[0, 2]], rtol=0, atol=0)
            torch.testing.assert_close(storage[:, -16:], initial[:, -16:], rtol=0, atol=0)
            return out, state

        actual, state = run(corrected)
        expected, upstream_state = run(packed_decode)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
        torch.testing.assert_close(state, upstream_state, atol=1e-5, rtol=1e-5)

    def test_gdn_state(self):
        from vllm_fl.components.ops import causal_conv1d_fn, causal_conv1d_update
        from vllm_fl.dispatch import with_preference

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

    def test_sigmoid_router(self):
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )

        from vllm_fl.components import ops

        hidden = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
        logits = torch.randn(8, 16, device="cuda")
        args = hidden, logits, 2, True, torch.int32
        expected = fused_topk(*args, scoring_func="sigmoid")
        torch.testing.assert_close(ops.topk_sigmoid(*args), expected[:2])

    def test_moe(self):
        from vllm_fl.components import ops
        from vllm_fl.dispatch import with_preference

        x = torch.randn(17, 2, 128, device="cuda", dtype=torch.bfloat16)
        logits = torch.rand(17, 8, device="cuda") + torch.arange(8, device="cuda")
        for policy in ("flagos", "vendor"):
            with with_preference(policy):
                out = torch.empty_like(x[:, 0])
                ops.moe_sum(x, out)
                torch.testing.assert_close(out, x.sum(dim=1))
                weights = torch.empty(17, 2, device="cuda")
                ids = torch.empty_like(weights, dtype=torch.int32)
                rows = torch.empty_like(ids)
                ops.topk_softmax(weights, ids, rows, logits, True)
                values, indices = logits.topk(2, dim=1)
                torch.testing.assert_close(weights, values.softmax(dim=1))
                torch.testing.assert_close(ids.long(), indices)
                torch.testing.assert_close(
                    rows,
                    torch.arange(34, device="cuda", dtype=torch.int32).view(2, 17).T,
                )

    def test_per_op_order_and_input_constraints(self):
        from vllm_fl.components.ops import store_cache_rows
        from vllm_fl.dispatch import (
            SelectionPolicy,
            get_default_manager,
            policy_context,
        )

        policy = SelectionPolicy.from_dict(
            prefer="vendor",
            per_op_order={"fl_qsa_store_cache_rows": ["flagos"]},
        )
        manager = get_default_manager()
        with policy_context(policy):
            self.assertEqual(
                manager.get_selected_impl_id("fl_qsa_store_cache_rows"),
                "flagos.qsa",
            )
            self.assertEqual(manager.get_selected_impl_id("moe_sum"), "vendor.cuda")
            # A policy that excludes native providers must not write an
            # unsupported cache, even when the global preference is vendor.
            cache = torch.zeros(2, device="cuda", dtype=torch.float32)
            with self.assertRaisesRegex(RuntimeError, "No allowed implementation"):
                store_cache_rows(cache, None, None)
            self.assertFalse(cache.any())

    def test_missing_kernel_is_filtered_before_launch(self):
        import flaggems_vllm

        from vllm_fl.components.ops import store_cache_rows
        from vllm_fl.dispatch import (
            SelectionPolicy,
            get_default_manager,
            policy_context,
        )

        cache = torch.zeros(1, 4, 1, 128, device="cuda", dtype=torch.bfloat16)
        slots = torch.tensor([0], device="cuda")
        rows = torch.ones(1, 128, device="cuda", dtype=cache.dtype)
        name = "fl_qsa_store_cache_rows"
        manager = get_default_manager()
        with patch.object(flaggems_vllm, "qsa_store_cache_rows", None):
            with policy_context(SelectionPolicy.from_dict(prefer="flagos")):
                self.assertEqual(
                    manager.get_selected_impl_id(name, cache, slots, rows),
                    "vendor.cuda",
                )
                store_cache_rows(cache, slots, rows)
                self.assertEqual(manager._called_ops[name], "vendor.cuda")
                torch.testing.assert_close(cache[0, 0], rows)
            with policy_context(
                SelectionPolicy.from_dict(per_op_order={name: ["flagos"]})
            ):
                with self.assertRaisesRegex(RuntimeError, "No allowed implementation"):
                    store_cache_rows(cache, slots, rows.zero_())
                self.assertTrue(cache[0, 0].all())

    def test_unsupported_inputs_stay_native(self):
        from importlib import import_module

        from vllm import _custom_ops
        from vllm.model_executor.layers.fused_moe.router import (
            fused_topk_router as router,
        )
        from vllm.model_executor.layers.mamba.ops import causal_conv1d as conv

        from vllm_fl.components import ops as b
        from vllm_fl.components.ops import qsa_prepare

        prep = import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_prepare")

        x = torch.empty(2, 4, device="cuda", dtype=torch.bfloat16)
        with (
            patch.object(prep, "qsa_prepare") as prepare,
            patch.object(conv, "causal_conv1d_update") as update,
            patch.object(router, "get_moe_padding_mask", return_value=x),
            patch.object(_custom_ops, "topk_softmax") as topk,
            patch.object(_custom_ops, "moe_sum") as reduce,
        ):
            qsa_prepare(main_kv_cache=x.view(torch.float8_e4m3fn), main_qkv=x)
            b.causal_conv1d_update(x, x, x, num_accepted_tokens=x)
            b.topk_softmax(x, x, x, x)
            b.moe_sum(x, x, x, x)
            self.assertIs(topk.call_args.kwargs["is_padding"], x)
            self.assertIs(reduce.call_args.args[-1], x)
            for original in (prepare, update, topk, reduce):
                original.assert_called_once()

    def test_qsa_cache_rows_and_policy(self):
        from vllm_fl.components.ops import store_cache_rows
        from vllm_fl.dispatch import get_default_manager, with_preference

        manager = get_default_manager()
        cache = torch.zeros(3, 4, 1, 128, device="cuda", dtype=torch.bfloat16)
        rows = torch.randn(3, 128, device="cuda", dtype=cache.dtype)
        slots = torch.tensor([7, -1, 4], device="cuda")
        expected = cache.clone()
        expected[1, 3, 0] = rows[0]
        expected[1, 0, 0] = rows[2]
        for policy in ("flagos", "vendor"):
            with with_preference(policy):
                for family, names in (
                    ("ihc", ("grouped_norm", "gate_mix", "combine", "combine_norm")),
                    ("ple", ("gate",)),
                    ("qsa", ("prepare", "store_cache_rows")),
                ):
                    provider = (
                        f"flagos.{family}" if policy == "flagos" else "vendor.cuda"
                    )
                    for op in names:
                        self.assertEqual(
                            manager.get_selected_impl_id(f"fl_{family}_{op}"), provider
                        )
                actual = cache.clone()
                store_cache_rows(actual, slots, rows)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
