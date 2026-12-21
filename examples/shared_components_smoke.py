# SPDX-License-Identifier: Apache-2.0
"""Exercise shared FL components on an unmodified upstream Qwen3-Next model."""

import os
import tempfile


def check_model(model):
    from vllm_fl.components.gdn import GDNFL, ChunkGatedDeltaRuleFL
    from vllm_fl.components.moe import RoutedExpertsFL, SoftmaxRouterFL

    assert type(model).__module__.startswith("vllm."), type(model)
    layer = model.model.layers[0]
    assert isinstance(layer.linear_attn, GDNFL)
    assert isinstance(layer.linear_attn.chunk_gated_delta_rule, ChunkGatedDeltaRuleFL)
    assert isinstance(layer.mlp.experts.router, SoftmaxRouterFL)
    assert isinstance(layer.mlp.experts.routed_experts, RoutedExpertsFL)
    return type(model).__module__


def main():
    os.environ["VLLM_MOE_SKIP_PADDING"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import Qwen3NextConfig

    from vllm import LLM, SamplingParams

    from vllm_fl.dispatch import get_default_manager

    config = Qwen3NextConfig(
        architectures=["Qwen3NextForCausalLM"],
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        linear_conv_kernel_dim=3,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        max_position_embeddings=512,
    )
    with tempfile.TemporaryDirectory() as path:
        config.save_pretrained(path)
        llm = LLM(
            model=path,
            distributed_executor_backend="uni",
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=True,
            moe_backend="triton",
            gdn_prefill_backend="triton",
            attention_backend="FLASH_ATTN",
            max_model_len=128,
            max_num_seqs=2,
            max_num_batched_tokens=128,
            gpu_memory_utilization=0.025,
            kv_cache_memory_bytes=134217728,
            disable_log_stats=True,
        )
        print("Upstream model", llm.apply_model(check_model))
        outputs = llm.generate(
            [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [8, 9]}],
            SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(outputs) == 2 and all(
            len(o.outputs[0].token_ids) == 3 for o in outputs
        )
        calls = get_default_manager()._called_ops
        native = os.getenv("VLLM_FL_PREFER") == "vendor"
        for op in (
            "fl_gdn_causal_conv1d_fn",
            "fl_gdn_causal_conv1d_update",
            "fl_gdn_chunk_gated_delta_rule",
            "topk_softmax",
            "moe_sum",
        ):
            provider = "flagos.gdn" if op.startswith("fl_gdn_") else "default.flagos"
            assert calls.get(op) == ("vendor.cuda" if native else provider), (op, calls)
            print(op, calls[op])


if __name__ == "__main__":
    main()
