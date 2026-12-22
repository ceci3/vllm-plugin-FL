# SPDX-License-Identifier: Apache-2.0
"""One or two H100s via the FL plugin. Uses synthetic weights, no downloads."""

import argparse
import os
import tempfile
from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch


def check_model(model):
    from vllm.platforms import current_platform
    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.components.gdn import GDNFL, ChunkGatedDeltaRuleFL
    from vllm_fl.components.ihc import GatedResidual
    from vllm_fl.components.moe import RoutedExpertsFL, SoftmaxRouterFL
    from vllm_fl.components.qsa import QSAFL
    from vllm_fl.dispatch.config.utils import get_platform_name
    from vllm_fl.platform import PlatformFL

    assert type(current_platform) is PlatformFL, type(current_platform)
    assert isinstance(current_platform, CudaPlatform)
    assert get_platform_name() == "nvidia"
    assert current_platform.is_cuda()
    worker = model.vllm_config.parallel_config.worker_cls
    assert worker == "vllm_fl.worker.worker.WorkerFL", worker
    print("Worker", worker)
    print("Platform", type(current_platform).__name__)
    backbone = model.model
    buffer = backbone.topk_indices_buffer
    assert buffer is not None and buffer.is_cuda
    linear = backbone.layers[0].linear_attn
    assert isinstance(linear, GDNFL)
    assert isinstance(linear.chunk_gated_delta_rule, ChunkGatedDeltaRuleFL)
    assert isinstance(backbone.layers[0].mlp.experts.routed_experts, RoutedExpertsFL)
    router = backbone.layers[0].mlp.experts.router
    assert isinstance(router, SoftmaxRouterFL)
    for layer in backbone.layers[1:]:
        assert isinstance(layer.self_attn, QSAFL)
        assert isinstance(layer.attn_hyper_connection, GatedResidual)
        assert layer.self_attn.topk_indices_buffer is buffer
    return type(model).__module__


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unfused", action="store_true", help="Exercise standalone kernels"
    )
    parser.add_argument("--native", action="store_true", help="Prefer native CUDA ops")
    parser.add_argument("--ple", action="store_true", help="Check PLE state index reuse")
    args = parser.parse_args()
    unfused = args.unfused
    if args.native:
        os.environ["VLLM_FL_PREFER"] = "vendor"
    if unfused:
        os.environ["VLLM_MOE_SKIP_PADDING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    # Inspect the live model without serializing callables across processes.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from transformers import Qwen4ExpTextConfig

    from vllm import LLM, SamplingParams

    tp = int(os.getenv("WORLD_SIZE", "1"))
    if tp > 1 and not os.getenv("FLAGCX_PATH"):
        raise RuntimeError("Set FLAGCX_PATH for the distributed FlagOS check")
    config = Qwen4ExpTextConfig(
        vocab_size=1024,
        ple_layer_ids=[1] if args.ple else [],
        eos_token_id=0,
        ngram_vocab_size_base=1024,
        heads_per_ngram=2,
        hidden_size=512,
        num_hidden_layers=3,
        layer_types=["linear_attention", "indexed_attention", "indexed_attention"],
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        # Upstream fuses QSA for 64 rotary dimensions and GDN for width 4.
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0 if unfused else 0.5,
        },
        # The persistent top-k kernel requires at least 512 compressed entries.
        indexer_budget=2048,
        indexer_compress_ratio=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        linear_conv_kernel_dim=3 if unfused else 4,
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
    from vllm.model_executor.layers.fused_moe.router import fused_topk_router
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.models.qwen4_exp.nvidia import qsa_indexer
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    originals = [
        (module, name, getattr(module, name))
        for module, name in (
            (qsa_indexer, "qsa_prepare"),
            (qsa, "qsa_store_cache_rows"),
            (qwen_gdn_linear_attn, "causal_conv1d_fn"),
            (qwen_gdn_linear_attn, "causal_conv1d_update"),
            (fused_topk_router, "vllm_topk_softmax"),
        )
    ]
    with tempfile.TemporaryDirectory() as path:
        config.save_pretrained(path)
        llm = LLM(
            model=path,
            **({"enable_prefix_caching": True} if args.ple else {}),
            tensor_parallel_size=tp,
            distributed_executor_backend="external_launcher" if tp > 1 else "uni",
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=True,
            moe_backend="triton",
            gdn_prefill_backend="triton",
            attention_backend="FLASH_ATTN",
            max_model_len=128,
            max_num_seqs=2,
            max_num_batched_tokens=5 if unfused else 128,
            gpu_memory_utilization=0.025,
            kv_cache_memory_bytes=134217728,
            disable_log_stats=True,
        )
        if tp == 1:
            from vllm_fl.worker.runner import ModelRunnerFL
            from vllm_fl.worker.worker import WorkerFL

            worker = llm.llm_engine.model_executor.driver_worker.worker
            assert type(worker) is WorkerFL
            assert type(worker.model_runner) is ModelRunnerFL
        model_type = llm.apply_model(check_model)
        assert model_type == ["vllm_fl.models.qwen4_exp.model"], model_type
        # In the unfused case the second prompt spans two scheduler steps.
        prompts = [
            {"prompt_token_ids": [1, 2, 3]},
            {"prompt_token_ids": [8, 9, 10, 11] if unfused else [8, 9]},
        ]
        params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
        import flag_gems
        import flaggems_vllm as gems

        from vllm.distributed import get_tp_group

        from vllm_fl.dispatch import get_default_manager

        prepare = import_module("flaggems_vllm.ops.qwen4.qsa_prepare")
        manager = get_default_manager()
        if not args.native:
            assert flag_gems.all_registered_ops()
        provider = "vendor.cuda" if args.native else "flagos.ihc"
        assert manager.get_selected_impl_id("fl_ihc_gate_mix") == provider
        if args.ple:
            from vllm_fl.components.ple import _AlignedPleMetadataBuilder

            outputs = llm.generate(prompts, params, use_tqdm=False)
            assert len(outputs) == 2
            assert all(len(result.outputs[0].token_ids) == 3 for result in outputs)
            gate = manager._called_ops["fl_ple_gate"]
            assert gate == ("vendor.cuda" if args.native else "flagos.ple"), gate
            runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
            ctx = runner.model_state._mamba_ctx
            checked = 0
            for index, group_id in enumerate(ctx.mamba_group_ids):
                for group in runner.attn_groups[group_id]:
                    builder = group.get_metadata_builder(0)
                    if isinstance(builder, _AlignedPleMetadataBuilder):
                        ids = builder.mamba_aligned_state_indices
                        assert ids is not None
                        assert ids.data_ptr() == ctx.aligned_state_indices[index].data_ptr()
                        checked += 1
            assert checked
            print("PLE shared state indices, prefill and decode OK", gate)
            return
        with ExitStack() as stack:
            kernels = {
                name: stack.enter_context(
                    patch.object(mod, name, wraps=getattr(mod, name))
                )
                for mod, name in (
                    (prepare, "_qsa_prepare_uncached"),
                    (gems, "qsa_store_cache_rows"),
                    (gems, "chunk_gated_delta_rule_fwd"),
                    (gems, "causal_conv1d_fn"),
                    (gems, "causal_conv1d_update"),
                    (gems, "moe_sum"),
                    (gems, "topk_softmax"),
                )
            }
            gate = stack.enter_context(
                patch.object(gems, "qwen4_hc_gate_reduce", wraps=gems.qwen4_hc_gate_reduce)
            )
            if tp > 1:
                cx = get_tp_group().device_communicator.pyflagcx_comm
                assert cx.available and not cx.disabled
                reduce = stack.enter_context(
                    patch.object(
                        cx.flagcx, "flagcxAllReduce", wraps=cx.flagcx.flagcxAllReduce
                    )
                )
            outputs = llm.generate(prompts, params, use_tqdm=False)
            print("FlagGems kernels", {k: v.call_count for k, v in kernels.items()})
            # Upstream fused GDN prefill and masked routing may skip the
            # standalone prefill convolution and top-k kernels respectively.
            required = ["causal_conv1d_update", "moe_sum", "chunk_gated_delta_rule_fwd"]
            if unfused:
                required.extend(
                    ["qsa_store_cache_rows", "causal_conv1d_fn", "topk_softmax"]
                )
            else:
                required.append("_qsa_prepare_uncached")
            for name in required:
                op = "qsa_prepare" if name == "_qsa_prepare_uncached" else name
                if op == "chunk_gated_delta_rule_fwd":
                    op = "chunk_gated_delta_rule"
                if op not in ("moe_sum", "topk_softmax"):
                    op = ("fl_" if op.startswith("qsa_") else "fl_gdn_") + op
                assert op in manager._called_ops, op
                if args.native:
                    assert manager._called_ops[op] == "vendor.cuda", op
                else:
                    assert kernels[name].called, name
            if args.native:
                assert not any(kernel.called for kernel in kernels.values())
            assert gate.called != args.native
            print("FlagGems HC calls", gate.call_count)
            if tp > 1:
                assert reduce.called
                print("FlagCX all-reduce calls", reduce.call_count)
        for module, name, original in originals:
            assert getattr(module, name) is original, name
        assert len(outputs) == 2
        for output in outputs:
            ids = output.outputs[0].token_ids
            assert len(ids) == 3 and all(0 <= i < config.vocab_size for i in ids)
        print("HC provider", manager.get_selected_impl_id("fl_ihc_gate_mix"))
        print("FL Qwen4Exp prefill + decode OK", model_type)


if __name__ == "__main__":
    main()
