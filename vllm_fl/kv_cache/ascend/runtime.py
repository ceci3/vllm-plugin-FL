# Copyright (c) 2026 BAAI. All rights reserved.
# KV initialization adapted from vLLM v0.32.0:
# https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu/model_runner.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend execution adapter for the upstream vLLM V2 model runner.

The upstream V2 request state, input preparation and sampler remain in use.
Only native KV layouts and block operations differ from the GPU implementation.
"""

from contextlib import AbstractContextManager, nullcontext
from copy import copy, deepcopy

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.aux_output_connector.worker import get_aux_output_connector
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    get_shared_kv_cache_layers,
    init_attn_backend,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    has_compiled_submodule,
)
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.ubatch_utils import maybe_build_ubatch_runner
from vllm.v1.worker.utils import bind_kv_cache_to_layers

from vllm_fl.compilation.ascend_graph import (
    AscendGraphModelState,
    AscendModelGraphManager,
)
from vllm_fl.kv_cache.ascend.block_table import AscendBlockTables
from vllm_fl.kv_cache.ascend.hybrid import (
    allocate_ascend_kv_cache,
    copy_block_planes,
    uses_dense_hybrid_cache,
    zero_block_planes,
)

# vLLM configures INFO handlers for the vllm namespace, not vllm_fl.
logger = init_logger("vllm.ascend.model_runner_v2")


class _AscendBlockZeroer:
    def __init__(self, planes):
        self.planes = planes

    def zero_block_ids(self, block_ids):
        zero_block_planes(self.planes, block_ids)

    def warmup(self, num_kv_blocks):
        if num_kv_blocks:
            self.zero_block_ids([0])


def configure(runner, vllm_config: VllmConfig):
    if vllm_config.compilation_config.cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ):
        raise NotImplementedError("Ascend V2 supports NONE/FULL_DECODE_ONLY graphs")
    runner.use_ascend_hybrid_cache = uses_dense_hybrid_cache(vllm_config.model_config)
    if runner.use_ascend_hybrid_cache and vllm_config.kv_transfer_config is not None:
        raise NotImplementedError(
            "Ascend dense hybrid KV transfer requires a connector that understands "
            "the separate convolution, SSM and attention block planes"
        )
    runner._ascend_manager_views = {}
    runner._ascend_block_planes = []


def _allocate_and_bind_kv_cache(runner, kv_cache_allocation_context=None):
    if runner.vllm_config.attention_config.hisparse_config is not None:
        raise NotImplementedError("Ascend V2 does not support HiSparse KV pools")
    with kv_cache_allocation_context or nullcontext():
        bind_views, managers, planes = allocate_ascend_kv_cache(
            runner.kv_cache_config,
            runner.device,
            runner.cache_config.get_resolved_kv_cache_layout(),
            runner.kernel_block_sizes,
            (group for groups in runner.attn_groups for group in groups),
            runner.use_ascend_hybrid_cache,
        )
    for name, target in get_shared_kv_cache_layers(runner.vllm_config).items():
        bind_views[name] = bind_views[target]
        if target in managers:
            managers[name] = managers[target]
    forward_context = runner.compilation_config.static_forward_context
    bind_kv_cache_to_layers(
        {name: view for name, view in bind_views.items() if name in forward_context},
        forward_context,
        num_attn_module=(
            2 if runner.model_config.hf_config.model_type == "longcat_flash" else 1
        ),
        kv_cache_groups=runner.kv_cache_config.kv_cache_groups,
    )
    runner._ascend_manager_views = managers
    runner._ascend_block_planes = planes
    # Dense recurrent state has no single affine B-first manager view.
    # The connector is rejected above, and block operations use planes.
    return managers


def initialize_kv_cache(
    runner,
    kv_cache_config: KVCacheConfig,
    is_profiling: bool = False,
    kv_cache_allocation_context: AbstractContextManager | None = None,
) -> None:
    # GPUWorker finalizes the PD interleave before KV cache initialization.
    runner.cp_interleave = runner.parallel_config.cp_kv_cache_interleave_size
    # V2 creates model_state in load_model(), after runner construction.
    if not isinstance(runner.model_state, AscendGraphModelState):
        runner.model_state = AscendGraphModelState(runner.model_state, runner)
    kv_cache_config = deepcopy(kv_cache_config)
    runner.kv_cache_config = kv_cache_config

    block_table_max_model_len = runner.max_model_len
    if runner.is_encoder_decoder:
        # Cross-attention block tables need to index encoder tokens, which
        # can exceed the decoder's max_model_len.
        block_table_max_model_len = max(
            block_table_max_model_len,
            runner.scheduler_config.max_num_encoder_input_tokens,
            getattr(runner.model_config.hf_config, "max_source_positions", 0),
        )

    block_sizes = []
    max_num_blocks_per_group = []
    slot_mapping_enabled = []
    dcp_sharded = []
    groups = kv_cache_config.kv_cache_groups
    for group in groups:
        if hasattr(group, "block_table_width"):
            block_sizes.append(group.block_size)
            slot_mapping_enabled.append(group.uses_slot_mapping)
            dcp_sharded.append(group.dcp_sharded)
            max_num_blocks_per_group.append(
                group.block_table_width(runner.vllm_config, block_table_max_model_len)
            )
            continue
        # Older wheels expose these properties on the group's KV spec.
        from vllm.v1.worker.block_table import get_block_table_width

        spec = group.kv_cache_spec
        block_sizes.append(spec.block_size)
        slot_mapping_enabled.append(getattr(spec, "first_spec", spec).uses_slot_mapping)
        dcp_sharded.append(spec.dcp_sharded)
        width = spec.max_num_blocks_per_req(
            runner.vllm_config, block_table_max_model_len
        )
        max_num_blocks_per_group.append(
            get_block_table_width(
                width,
                spec.block_size,
                token_alignment=spec.block_table_token_alignment,
            )
        )

    target_attn_layer_names = None
    if isinstance(runner.speculator, DraftModelSpeculator):
        # Adaptive verification validates target attention separately.
        target_attn_layer_names = {
            layer_name
            for group in runner.kv_cache_config.kv_cache_groups
            for layer_name in group.layer_names
        } - runner.speculator.draft_attn_layer_names
    draft_attn_layer_names = None
    if isinstance(runner.speculator, DraftModelSpeculator):
        draft_attn_layer_names = runner.speculator.draft_attn_layer_names
    # Metadata builders select attention kernels that need JIT warmup.
    with runner.jit_warmup_registry.activate():
        (
            runner.attn_groups,
            attn_cg_support,
            runner.kernel_block_sizes,
        ) = init_attn_backend(
            runner.kv_cache_config,
            runner.vllm_config,
            runner.device,
            draft_layer_names=draft_attn_layer_names,
        )
    additional_attn_cg_support = runner.model_state.get_additional_cg_support()
    attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
    # The speculator clears the flag at load time when the checkpoint has
    # no confidence head, so it holds the effective value.
    runner.adaptive_verification = maybe_create_adaptive_verification_manager(
        enable_adaptive_verification=getattr(
            runner.speculator, "enable_adaptive_verification", False
        ),
        attn_groups=runner.attn_groups,
        req_states=runner.req_states,
        query_start_loc=runner.input_buffers.query_start_loc,
        num_bonus_tokens=runner.model_state.num_new_sampled_tokens_per_step,
        max_total_logits=get_max_chunk_logits(runner.vocab_size),
        vllm_config=runner.vllm_config,
        target_layer_names=target_attn_layer_names,
        additional_attn_cg_support=additional_attn_cg_support,
    )

    table_options = {}
    if groups and hasattr(groups[0], "sliding_window_reach"):
        table_options["sliding_window_reach"] = [g.sliding_window_reach for g in groups]
    runner.block_tables = AscendBlockTables(
        **table_options,
        block_sizes=block_sizes,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
        max_num_blocks_per_group=max_num_blocks_per_group,
        device=runner.device,
        slot_mapping_enabled=slot_mapping_enabled,
        dcp_sharded=dcp_sharded,
        cp_size=runner.dcp_size,
        cp_rank=runner.dcp_rank,
        cp_interleave=runner.cp_interleave,
    )
    if hasattr(runner, "pcp_manager"):
        if runner.pcp_manager is not None:
            runner.pcp_manager.set_block_tables(runner.block_tables)
    else:
        runner.pcp_manager = pcp.maybe_build_pcp_manager(
            runner.vllm_config,
            runner.device,
            runner.supports_mm_inputs,
            runner.block_tables,
            cls=runner.pcp_manager_cls,
        )
    runner.ubatch_runner = maybe_build_ubatch_runner(
        runner.vllm_config,
        runner.device,
        runner.model_state,
        runner.attn_groups,
        runner.kv_cache_config,
        runner.max_num_reqs,
    )
    if runner.speculator is not None:
        runner.speculator.pcp_manager = runner.pcp_manager
    initialize_mamba_ssu_backend(
        runner.vllm_config.mamba_config,
        runner.kv_cache_config,
        use_replayssm=runner.cache_config.use_replayssm,
    )
    piecewise_capture_available = bool(
        envs.VLLM_USE_BREAKABLE_CUDAGRAPH or has_compiled_submodule(runner.model)
    )
    if runner.adaptive_verification is not None:
        runner.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
            runner.compilation_config.cudagraph_mode,
            piecewise_capture_available=piecewise_capture_available,
        )
    cudagraph_mode = runner.compilation_config.resolve_cudagraph_mode_and_sizes(
        attn_cg_support.min_cg_support,
        attn_cg_support.min_cg_attn_backend,
        runner.decode_query_len,
        use_v2_model_runner=True,
        kv_cache_config=runner.kv_cache_config,
        max_num_reqs=runner.max_num_reqs,
        is_profiling=is_profiling,
        piecewise_capture_available=piecewise_capture_available,
    )
    runner.cudagraph_manager = AscendModelGraphManager(
        runner.vllm_config,
        runner.device,
        cudagraph_mode,
        decode_query_len=runner.decode_query_len,
        lora_capture_cases=runner.lora_capture_cases,
        varlen_decode=runner.adaptive_verification is not None,
        ubatch_runner=runner.ubatch_runner,
    )
    if runner.cache_config.kv_sharing_fast_prefill and runner.pcp_manager is None:
        runner.fast_prefill = FastPrefillHelper(
            runner.cudagraph_manager, runner.max_num_tokens
        )
    check_attention_cp_compatibility(runner.vllm_config, target_attn_layer_names)
    if isinstance(runner.speculator, DraftModelSpeculator):
        # HACK(woosuk)
        runner.speculator.set_attn(
            runner.model_state,
            runner.kv_cache_config,
            runner.block_tables,
            runner.input_buffers,
            runner.attn_groups,
        )
    if runner.speculator is not None:
        # After set_attn, so the speculator can size its cudagraph mode
        # to its own attention support.
        runner.speculator.init_cudagraph_manager(cudagraph_mode)

    # Capture warmup providers that depend on allocated KV-cache strides.
    with runner.jit_warmup_registry.activate():
        kv_caches_dict = _allocate_and_bind_kv_cache(
            runner, kv_cache_allocation_context=kv_cache_allocation_context
        )
    runner.kv_caches = [
        cache for cache in kv_caches_dict.values() if cache.device == runner.device
    ]
    runner.model_state.initialize_kv_cache(runner.kv_cache_config, runner.block_tables)
    if is_profiling:
        runner.kv_connector = NO_OP_KV_CONNECTOR
    else:
        runner.kv_connector = get_kv_connector(runner.vllm_config, kv_caches_dict)

        # AuxOutput connector requires resolved kv_cache_config.
        if runner.vllm_config.aux_output_config.enabled:
            runner.aux_output_connector = get_aux_output_connector(
                runner.model, runner.vllm_config, kv_cache_config
            )


def release(runner):
    from vllm_fl.compilation.graph_params import clear_graph_params

    if isinstance(getattr(runner, "cudagraph_manager", None), AscendModelGraphManager):
        runner.cudagraph_manager.release_graphs()
    runner._ascend_manager_views.clear()
    runner._ascend_block_planes.clear()
    runner.kv_block_zeroer = None
    clear_graph_params()


def _init_kv_zero_meta(runner):
    runner.kv_block_zeroer = _AscendBlockZeroer(runner._ascend_block_planes)


def update_requests(runner, scheduler_output, update):
    batch = copy(scheduler_output)
    batch.kv_cache_block_copies = []
    update(batch)
    copy_block_planes(
        runner._ascend_block_planes, scheduler_output.kv_cache_block_copies
    )
