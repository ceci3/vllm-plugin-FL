# SPDX-License-Identifier: Apache-2.0
"""GDN provider eligibility and calling conventions."""

from functools import partial

import torch

from .component_ops import _flagos


def _supports_chunk(native, *args, **kwargs):
    # The packed FlagGems kernel builds chunk indices dynamically. Preserve
    # native execution during capture and for specialized output contracts.
    if args or "q" not in kwargs:
        return False
    q = kwargs["q"]
    return (
        q.dtype == torch.bfloat16
        and q.shape[-1] == kwargs["v"].shape[-1] == 128
        and q.shape[2] == kwargs["v"].shape[2]
        and kwargs.get("cu_seqlens") is not None
        and not kwargs.get("use_qk_l2norm_in_kernel", True)
        and kwargs.get("core_attn_out") is None
        and kwargs.get("aiter_prefill_metadata") is None
        and not (q.is_cuda and torch.cuda.is_current_stream_capturing())
    )


def _chunk(kernel, native, **kwargs):
    from vllm.triton_utils.allocation import set_triton_allocator

    q = kwargs["q"]
    # Some autotuning configurations request scratch before the first MoE.
    set_triton_allocator(q.device)
    state = kwargs["initial_state"]
    # vLLM stores [V, K], FlagGems stores [K, V]. Use the low-level FLA
    # entry to retain FP32 gates and recurrent state, including mixed batches.
    _, out, _, last, *_ = kernel(
        q=q,
        k=kwargs["k"],
        v=kwargs["v"],
        g=kwargs["g"],
        beta=kwargs["beta"],
        scale=q.shape[-1] ** -0.5,
        initial_state=None if state is None else state.transpose(-1, -2).contiguous(),
        output_final_state=kwargs["output_final_state"],
        # FlagGems caches metadata by object identity. Scheduler buffers are reused.
        cu_seqlens=kwargs["cu_seqlens"].to(dtype=torch.long, copy=True),
    )
    return out, None if last is None else last.transpose(-1, -2).contiguous()


def _supports_conv(x, weight, bias, *args, **kwargs):
    slots = kwargs.get("cache_indices")
    return (
        not args
        and x.dtype == torch.bfloat16
        and 2 <= weight.shape[-1] <= 7
        and slots is not None
        and slots.is_contiguous()
    )


def _supports_update(x, state, weight, bias, activation, *args, **kwargs):
    slots = kwargs.get("conv_state_indices")
    return (
        not args
        and x.ndim == 2
        and x.dtype == state.dtype == torch.bfloat16
        and 2 <= weight.shape[-1] <= 7
        and slots is not None
        and slots.is_contiguous()
        and all(
            kwargs.get(k) is None
            for k in ("num_accepted_tokens", "query_start_loc", "out")
        )
    )


def _conv(kernel, *args, **kwargs):
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    kwargs.setdefault("null_block_id", NULL_BLOCK_ID)
    return kernel(*args, **kwargs)


def _update(kernel, *args, **kwargs):
    # The vLLM update contract writes the packed input in place.
    return args[0].copy_(_conv(kernel, *args, **kwargs))


def _native(name, *args, **kwargs):
    if name == "chunk_gated_delta_rule":
        native, *inputs = args
        return native(*inputs, **kwargs)
    from vllm.model_executor.layers.mamba.ops import causal_conv1d

    return getattr(causal_conv1d, name)(*args, **kwargs)


def providers():
    gems = "flaggems_vllm"
    for name, optimized in (
        (
            "chunk_gated_delta_rule",
            _flagos(gems, "chunk_gated_delta_rule_fwd", _supports_chunk, _chunk),
        ),
        ("causal_conv1d_fn", _flagos(gems, "causal_conv1d_fn", _supports_conv, _conv)),
        (
            "causal_conv1d_update",
            _flagos(gems, "causal_conv1d_update", _supports_update, _update),
        ),
    ):
        yield f"fl_gdn_{name}", partial(_native, name), optimized
