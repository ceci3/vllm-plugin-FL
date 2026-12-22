# Copyright (c) 2026 BAAI. All rights reserved.

"""AMD compatibility for the upstream vLLM V2 model runner."""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
_weak_ref_libraries: list[torch.library.Library] = []


def _weak_ref_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.numel() == 0:
        return tensor

    # The graph pool owns this allocation. As in PyTorch's cudagraph_trees,
    # reconstruct a view over a bare pointer without retaining the source storage.
    storage = tensor.untyped_storage()
    construct_storage = torch._C._construct_storage_from_data_pointer
    borrowed = construct_storage(storage.data_ptr(), tensor.device, storage.nbytes())
    result = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
        borrowed, tensor.storage_offset(), tensor.size(), tensor.stride()
    )
    if tensor.is_conj():
        torch._C._set_conj(result, True)
    if tensor.is_neg():
        torch._C._set_neg(result, True)
    return result


def _register_weak_ref_cuda_kernel() -> None:
    if _weak_ref_libraries:
        return
    # A native ROCm build provides this CUDA-key kernel in _C_stable_libtorch.
    # The EMPTY wheel only has a throwing Composite fallback.
    if torch._C._dispatch_has_kernel_for_dispatch_key("_C::weak_ref_tensor", "CUDA"):
        return
    library = torch.library.Library("_C", "IMPL", "CUDA")
    library.impl("weak_ref_tensor", _weak_ref_tensor)
    # A torch.library registration lives as long as its Library object.
    _weak_ref_libraries.append(library)
