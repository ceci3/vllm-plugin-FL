# SPDX-License-Identifier: Apache-2.0
"""Device setup and cache capabilities used by the shared worker."""

import gc
import logging
import os
from contextlib import nullcontext

import torch

from vllm.device_allocator import get_mem_allocator_instance
from vllm.platforms import current_platform
from vllm.utils.mem_utils import MemorySnapshot
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.utils import request_memory


def cache_runtime(device):
    if device.type == "npu":
        from vllm_fl.kv_cache.ascend import runtime

        return runtime
    return None


def _is_hybrid_kv_model(vllm_config) -> bool:
    """Whether the model mixes linear-attention layers with full attention.

    Kunlunxin stores the attention KV cache of such models (Qwen3-Next /
    Qwen3.5 / Qwen3.6) in the fused ``[2, blocks, ...]`` layout that only the
    fused paged write path fills correctly.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "mamba_cache_mode", "none") in ("align", "all"):
        return True
    model_config = getattr(vllm_config, "model_config", None)
    try:
        if getattr(model_config, "is_hybrid", False):
            return True
    except Exception:
        # Some model configs cannot resolve is_hybrid before initialization.
        # Fall back to inspecting the Hugging Face layer types below.
        pass
    hf_config = getattr(model_config, "hf_text_config", None)
    layer_types = getattr(hf_config, "layer_types", None) or ()
    return any(layer_type != "full_attention" for layer_type in layer_types)


def configure_worker(config, platform, rank):
    if platform.device_type == "gcu":
        os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton-cache-fl-rank-{rank}")
    # Split writes use the wrong KV block on Kunlunxin hybrid models.
    if platform.vendor_name == "kunlunxin" and _is_hybrid_kv_model(config):
        os.environ.setdefault("USE_RESHAPE_AND_CACHE_FLASH", "1")


def _normalize_process_group_backend(backend: str) -> str:
    """Return the torch.distributed backend for the active platform."""
    if current_platform.device_type == "ptpu" and backend in {"flagcx", "nccl"}:
        return "pccl"
    if current_platform.device_type == "npu" and backend == "flagcx":
        # CommunicatorFL uses FlagCX for tensor-parallel collectives; torch
        # process groups still use the NPU's native backend.
        return "hccl"
    if backend == "flagcx" and getattr(current_platform, "vendor_name", None) == "amd":
        # Keep Torch process groups on RCCL. CommunicatorFL submits TP
        # collectives to FlagCX directly, including during HIP graph capture.
        return "nccl"
    return backend


def init_device(self):
    if self.device_config.device_type == current_platform.device_type:
        # This env var set by Ray causes exceptions with graph building.
        os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
        parallel_config = self.parallel_config
        # vLLM slices physical IDs for non-CUDA-like platforms per DP rank.
        # A local rank already indexes into this slice. A full device list
        # (e.g. CUDA --device-ids) still requires the DP offset.
        assigned_ids = parallel_config.assigned_physical_gpu_ids
        local_world_size = parallel_config.local_world_size
        rank_slice_assigned = (
            assigned_ids is not None and len(assigned_ids) == local_world_size
        )
        if (
            not rank_slice_assigned
            and parallel_config.distributed_executor_backend
            not in ("ray", "external_launcher")
            and parallel_config.data_parallel_backend != "ray"
            and parallel_config.nnodes_within_dp == 1
        ):
            # Use local DP rank if available, otherwise use global DP rank.
            dp_local_rank = self.parallel_config.data_parallel_rank_local
            if dp_local_rank is None:
                dp_local_rank = self.parallel_config.data_parallel_index

            self.local_rank += dp_local_rank * local_world_size

        # Publish the logical-to-physical mapping for topology queries
        # such as NIC affinity and P2P checks.
        if assigned_ids is not None:
            from vllm.platforms.interface import set_assigned_physical_gpu_ids

            set_assigned_physical_gpu_ids(assigned_ids)
            assert self.local_rank < len(assigned_ids), (
                f"local_rank {self.local_rank} is out of bounds for "
                f"assigned_physical_gpu_ids {assigned_ids}"
            )
            # NOTE(patch pr45026): local_world_size is derived from
            # parallel_config.nnodes, which is only set for the "mp"
            # multi-node backend. With the "ray"/"external_launcher"
            # backends nnodes stays 1, so local_world_size collapses to
            # the full world_size and this check wrongly fires on
            # cross-node deployments. assigned_physical_gpu_ids is already
            # per-node and the local_rank bound above fully validates the
            # mapping for these backends, so skip the check for them.
            if parallel_config.distributed_executor_backend not in (
                "ray",
                "external_launcher",
            ):
                assert local_world_size <= len(assigned_ids), (
                    f"local_world_size ({local_world_size})"
                    " exceeds assigned_physical_gpu_ids count "
                    f"({len(assigned_ids)})"
                )
        else:
            assert self.local_rank < torch.accelerator.device_count(), (
                f"DP adjusted local rank {self.local_rank} is out of "
                f"bounds for {torch.accelerator.device_count()} devices."
            )

        visible_device_index = current_platform.logical_device_id_to_visible_device_id(
            self.local_rank
        )
        self.device = torch.device(
            f"{current_platform.device_type}:{visible_device_index}"
        )
        current_platform.set_device(self.device)

        current_platform.check_if_supports_dtype(self.model_config.dtype)

        # Initialize the distributed environment BEFORE taking
        # memory snapshot
        # This ensures NCCL buffers are allocated before we measure
        # available memory
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            _normalize_process_group_backend(current_platform.dist_backend),
        )

        if current_platform.device_type == "npu":
            from vllm_fl.dispatch.backends.vendor.ascend.impl.triton_utils import (
                init_device_properties_triton,
            )

            init_device_properties_triton()

        # Set random seed.
        set_random_seed(self.model_config.seed)

        # Now take memory snapshot after NCCL is initialized
        gc.collect()
        torch.accelerator.empty_cache()

        # take current memory snapshot
        self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
        self.requested_memory = request_memory(init_snapshot, self.cache_config)
        self.localized_resources = None
        self.init_free_memory = init_snapshot.free_memory
    else:
        raise RuntimeError(f"Unsupported device type: {self.device_config.device}")


def needs_device_init(platform):
    return platform.device_type != "cuda" or (
        _normalize_process_group_backend(platform.dist_backend) != platform.dist_backend
    )


def memory_budget(worker):
    if current_platform.device_type == "txda":
        budget = worker.cache_config.kv_cache_memory_bytes
        if budget is None:
            try:
                budget = int(os.environ.get("VLLM_TXDA_KV_CACHE_SIZE", 20 << 30))
            except ValueError as exc:
                raise ValueError("TXDA KV cache memory must be positive") from exc
        if budget <= 0:
            raise ValueError("TXDA KV cache memory must be positive")
        return budget
    return None


def worker_extensions(platform):
    if getattr(platform, "vendor_name", None) == "iluvatar":
        from . import iluvatar

        return iluvatar
    return None


def memory_pool_context(model_config, tag: str):
    # Ascend allocates weights and KV cache through torch_npu. The empty
    # vLLM build has no CuMem sleep-mode allocator.
    if current_platform.device_type == "npu":
        return nullcontext()

    if current_platform.is_cuda_alike() and not model_config.enable_cumem_allocator:
        return nullcontext()

    if current_platform.is_xpu() and not model_config.enable_sleep_mode:
        return nullcontext()

    if current_platform.is_cpu():
        return nullcontext()

    # Backends without sleep-mode support use ordinary allocations when
    # sleep is disabled. Keep explicit sleep requests on the allocator
    # path so unsupported backends still report an error.
    if (
        not current_platform.is_sleep_mode_available()
        and not model_config.enable_sleep_mode
    ):
        return nullcontext()

    allocator = get_mem_allocator_instance()
    if tag == "weights":
        assert allocator.get_current_usage() == 0, (
            "CuMem allocator can only be used for one instance per process."
        )
    return allocator.use_memory_pool(tag=tag)


def report_memory_budget(worker, budget):
    if current_platform.device_type == "musa" and budget <= 0:
        logging.getLogger(__name__).error(
            "MUSA KV cache memory budget exhausted on %s: requested=%d, "
            "graph=%d, available=%d bytes",
            worker.device,
            worker.requested_memory,
            worker.cudagraph_memory_estimate,
            budget,
        )
