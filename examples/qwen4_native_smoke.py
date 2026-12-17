# SPDX-License-Identifier: Apache-2.0
"""Single-GPU smoke for the FL plugin. Uses synthetic weights, no downloads."""

import os
import tempfile


def check_model(model):
    backbone = model.model
    buffer = backbone.topk_indices_buffer
    assert buffer is not None and buffer.is_cuda
    assert hasattr(backbone.layers[0], "linear_attn")
    for layer in backbone.layers[1:]:
        assert layer.self_attn.topk_indices_buffer is buffer
    return type(model).__module__


def main():
    os.environ["VLLM_FL_NATIVE_QWEN4"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    # Inspect the live model without serializing callables across processes.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from transformers import Qwen4ExpTextConfig
    from vllm import LLM, SamplingParams

    config = Qwen4ExpTextConfig(
        vocab_size=1024,
        hidden_size=512,
        num_hidden_layers=3,
        layer_types=["linear_attention", "indexed_attention", "indexed_attention"],
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        # The persistent top-k kernel requires at least 512 compressed entries.
        indexer_budget=2048,
        indexer_compress_ratio=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        hc_count=4,
        hc_lowrank=128,
        output_gate_type="silu",
        max_position_embeddings=512,
        architectures=["Qwen4ExpForCausalLM"],
    )
    with tempfile.TemporaryDirectory() as path:
        config.save_pretrained(path)
        llm = LLM(
            model=path,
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
            gpu_memory_utilization=0.15,
            disable_log_stats=True,
        )
        model_type = llm.apply_model(check_model)
        assert model_type == ["vllm_fl.models.qwen4_exp.model"], model_type
        prompts = [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [8, 9]}]
        params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
        outputs = llm.generate(prompts, params, use_tqdm=False)
        assert len(outputs) == 2
        for output in outputs:
            ids = output.outputs[0].token_ids
            assert len(ids) == 3 and all(0 <= i < config.vocab_size for i in ids)
        print("FL Qwen4Exp prefill + decode OK", model_type)


if __name__ == "__main__":
    main()
