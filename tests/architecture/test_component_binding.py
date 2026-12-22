# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm_fl.components.layers import Backend, ComponentFactory, LayerSpec
from vllm_fl.models.qwen4_exp.components import FACTORY
from vllm_fl.models.qwen4_exp.spec import layer_spec


class TestLayerBinding(unittest.TestCase):
    def spec(self, index=0, kind="qwen_sparse_attention", heads=4):
        config = SimpleNamespace(ple_layer_ids=[5, 1, 5], indexer_n_heads=heads)
        return layer_spec(config, index, kind, {"qwen_sparse_attention"})

    def test_ple_ordinal(self):
        self.assertEqual(self.spec().ple_index, 0)
        self.assertEqual(self.spec(4).ple_index, 1)
        self.assertNotIn("ple", FACTORY.bind(self.spec(1)))

    def test_gdn_precedes_indexer(self):
        self.assertEqual(self.spec(1, "linear_attention").attention, "gdn")

    def test_gqa_without_indexer(self):
        self.assertEqual(self.spec(heads=None).attention, "gqa")

    def test_mtp_explicit_type(self):
        self.assertEqual(self.spec(80).components(), ("qsa", "moe", "ihc"))

    def test_existing_device_registration_wins(self):
        from vllm.model_executor.custom_op import op_registry_oot

        from vllm_fl.components import register_components

        device_impl = object()
        with patch.dict(op_registry_oot, {"RoutedExperts": device_impl}):
            register_components()
            self.assertIs(op_registry_oot["RoutedExperts"], device_impl)

    def test_legacy_component_policy(self):
        from vllm_fl.dispatch.policy import SelectionPolicy

        old = ["impl:flagos.qwen4", "vendor"]
        policy = SelectionPolicy.from_dict(
            per_op_order={
                "fl_qwen4_qsa_prepare": old,
                "fl_qwen4_hc_gate_mix": old,
                "fl_qwen4_ple_gate": old,
                "fl_ple_gate": ["reference"],
            }
        )
        self.assertEqual(
            policy.per_op_order_dict,
            {
                "fl_qsa_prepare": ["impl:flagos.qsa", "vendor"],
                "fl_ihc_gate_mix": ["impl:flagos.ihc", "vendor"],
                "fl_ple_gate": ["reference"],
            },
        )

    def test_legacy_gdn_policy(self):
        from vllm_fl.dispatch.policy import SelectionPolicy

        policy = SelectionPolicy.from_dict(
            per_op_order={
                "fl_qwen4_causal_conv1d_fn": ["impl:flagos.qwen4"],
                "fl_qwen4_causal_conv1d_update": ["flagos"],
                "fl_gdn_causal_conv1d_update": ["vendor"],
            }
        )
        self.assertEqual(
            policy.get_per_op_order("fl_gdn_causal_conv1d_fn"), ["impl:flagos.gdn"]
        )
        self.assertEqual(
            policy.get_per_op_order("fl_gdn_causal_conv1d_update"), ["vendor"]
        )

    def test_default_layers_need_no_cuda_platform_probe(self):
        from vllm.model_executor.custom_op import op_registry_oot
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

        from vllm_fl.components import register_components
        from vllm_fl.components.gdn import GDNFL, ChunkGatedDeltaRuleFL
        from vllm_fl.components.ihc import GatedResidual
        from vllm_fl.components.moe import RoutedExpertsFL, SoftmaxRouterFL
        from vllm_fl.components.ple import PLELayerFL
        from vllm_fl.components.qsa import QSAFL

        self.enterContext(patch.dict(op_registry_oot))
        register_components()
        register_components()
        self.assertIs(op_registry_oot["RoutedExperts"], RoutedExpertsFL)
        # No CUDA query or vendor identity on the simulated platform.
        with patch("vllm.platforms.current_platform", SimpleNamespace()):
            sparse = FACTORY.build(self.spec())
            linear = FACTORY.build(self.spec(1, "linear_attention"))
        self.assertIs(sparse["qsa"], QSAFL)
        self.assertIs(sparse["ihc"], GatedResidual)
        self.assertIs(sparse["ple"], PLELayerFL)
        self.assertIs(linear["gdn"], QwenGatedDeltaNetAttention)
        self.assertIs(op_registry_oot["QwenGatedDeltaNetAttention"], GDNFL)
        self.assertIs(op_registry_oot["ChunkGatedDeltaRule"], ChunkGatedDeltaRuleFL)
        self.assertIs(op_registry_oot["FusedTopKRouter"], SoftmaxRouterFL)
        self.assertIs(sparse["moe"], Qwen4ExpSparseMoeBlock)
        self.assertIs(linear["moe"], Qwen4ExpSparseMoeBlock)

    def test_qsa_override_only_changes_the_attention_class(self):
        class CustomPlatform:
            qwen4_qsa_cls = "example.CustomQSA"

        bound = FACTORY.bind(self.spec())
        with (
            patch("vllm.platforms.current_platform", CustomPlatform()),
            patch("vllm.utils.import_utils.resolve_obj_by_qualname") as resolve,
        ):
            self.assertIs(bound["qsa"].load(), resolve.return_value)
            resolve.assert_called_once_with("example.CustomQSA")
        self.assertEqual(bound["moe"].name, "moe")

    def test_indexed_attention_and_mega_moe(self):
        config = SimpleNamespace(ple_layer_ids=[], indexer_n_heads=4)
        spec = layer_spec(
            config, 3, "indexed_attention", {"indexed_attention"}, mega_moe=True
        )
        bound = FACTORY.bind(spec)
        self.assertEqual(bound["qsa"].name, "qsa")
        self.assertEqual(bound["mega_moe"].name, "upstream.mega_moe")
        self.assertNotIn("moe", bound)

    def test_invalid_layer(self):
        with self.assertRaisesRegex(ValueError, "invalid.*layer 9"):
            self.spec(9, "invalid")

    def test_missing_backend(self):
        with self.assertRaisesRegex(ValueError, "Layer 7: no csa backend"):
            FACTORY.bind(LayerSpec(7, "csa", "moe", "ihc"))

    def test_duplicate_registration(self):
        backend = Backend("qsa", "test", lambda: object)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ComponentFactory([backend, backend])
