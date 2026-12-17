# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

from vllm_fl.components.layers import Backend, ComponentFactory, LayerSpec
from vllm_fl.hardware import platform_vendor
from vllm_fl.models.qwen4_exp.components import FACTORY
from vllm_fl.models.qwen4_exp.spec import layer_spec


class TestLayerBinding(unittest.TestCase):
    def spec(self, index=0, kind="qwen_sparse_attention", heads=4):
        config = SimpleNamespace(ple_layer_ids=[5, 1, 5], indexer_n_heads=heads)
        return layer_spec(config, index, kind, {"qwen_sparse_attention"})

    def test_platform_vendor(self):
        platform = SimpleNamespace(is_cuda=lambda: True, device_type="cuda")
        self.assertEqual(platform_vendor(platform), "nvidia")
        platform.vendor_name = "thead"
        self.assertEqual(platform_vendor(platform), "thead")
        with self.assertRaisesRegex(ValueError, "cpu"):
            platform_vendor(SimpleNamespace(is_cuda=lambda: False, device_type="cpu"))

    def test_ple_ordinal(self):
        self.assertEqual(self.spec().ple_index, 0)
        self.assertEqual(self.spec(4).ple_index, 1)
        self.assertNotIn("ple", FACTORY.bind(self.spec(1), "nvidia"))

    def test_gdn_precedes_indexer(self):
        self.assertEqual(self.spec(1, "linear_attention").attention, "gdn")

    def test_gqa_without_indexer(self):
        self.assertEqual(self.spec(heads=None).attention, "gqa")

    def test_mtp_explicit_type(self):
        self.assertEqual(self.spec(80).components(), ("qsa", "moe", "ihc"))

    def test_override_is_local_to_qsa(self):
        default = FACTORY.bind(self.spec(), "nvidia")
        vendor = FACTORY.bind(self.spec(), "thead")
        self.assertEqual(default.pop("qsa").name, "upstream.qsa")
        self.assertEqual(vendor.pop("qsa").name, "thead.qsa")
        self.assertEqual(default, vendor)

    def test_indexed_attention_and_mega_moe(self):
        config = SimpleNamespace(ple_layer_ids=[], indexer_n_heads=4)
        spec = layer_spec(
            config, 3, "indexed_attention", {"indexed_attention"}, mega_moe=True
        )
        bound = FACTORY.bind(spec, "nvidia")
        self.assertEqual(bound["qsa"].name, "upstream.qsa")
        self.assertEqual(bound["mega_moe"].name, "upstream.mega_moe")
        self.assertNotIn("moe", bound)

    def test_invalid_layer(self):
        with self.assertRaisesRegex(ValueError, "invalid.*layer 9"):
            self.spec(9, "invalid")

    def test_missing_backend(self):
        with self.assertRaisesRegex(ValueError, "Layer 7: no csa backend"):
            FACTORY.bind(LayerSpec(7, "csa", "moe", "ihc"), "nvidia")

    def test_duplicate_registration(self):
        backend = Backend("qsa", "test", lambda: object)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ComponentFactory([backend, backend])
