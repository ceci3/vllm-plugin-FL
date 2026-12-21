# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt standalone GDN convolutions, leaving fused kernels to vLLM."""

from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

from . import ops


class ChunkGatedDeltaRuleFL(gdn.ChunkGatedDeltaRule):
    # Only the Triton/FLA path has this contract. Keep the upstream backend
    # selection and leave other consumers of the process-wide registry alone.
    managed = False

    def forward_native(self, *args, **kwargs):
        if not self.managed:
            return super().forward_native(*args, **kwargs)
        return ops.chunk_gated_delta_rule(super().forward_native, *args, **kwargs)


class GDNFL(gdn.QwenGatedDeltaNetAttention):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self._managed = getattr(config, "model_type", None) == "qwen4_exp_text"
        if isinstance(self.chunk_gated_delta_rule, ChunkGatedDeltaRuleFL):
            self.chunk_gated_delta_rule.managed = self._managed

    def _conv_state(self):
        state = self.kv_cache[0]
        return state if gdn.is_conv_state_dim_first() else state.transpose(-1, -2)

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):
        if not self._managed:
            return super()._forward_core(mixed_qkv, b, a, core_attn_out)
        batch = gdn.get_forward_context().attn_metadata
        metadata = batch.get(self.prefix) if isinstance(batch, dict) else None
        # vLLM handles warmup, speculative sequences and the packed decode
        # fast path (which calls our _forward_core_decode_non_spec below).
        if (
            metadata is None
            or metadata.spec_sequence_masks is not None
            or (
                not metadata.num_prefills
                and (
                    not metadata.num_decodes
                    or self.use_replayssm
                    or self.enable_packed_recurrent_decode
                )
            )
        ):
            return super()._forward_core(mixed_qkv, b, a, core_attn_out)

        num_tokens = metadata.num_actual_tokens
        x = mixed_qkv[:num_tokens]
        if not metadata.num_prefills:
            indices = metadata.non_spec_state_indices_tensor[:num_tokens]
            conv = self._update_conv(x, indices, validate_data=True)
            self._decode_rows(
                conv,
                a[:num_tokens],
                b[:num_tokens],
                core_attn_out[:num_tokens],
                metadata,
            )
            return

        state = self._conv_state()
        weight = self.conv1d.weight.squeeze(1)
        if (
            not metadata.num_decodes
            and self.conv1d.bias is None
            and self.activation in ("silu", "swish")
            and gdn.gdn_prefill_conv_supported(
                x, weight, state, self.head_k_dim, self.head_v_dim
            )
        ):
            return super()._forward_core(mixed_qkv, b, a, core_attn_out)

        conv = ops.causal_conv1d_fn(
            x.T,
            weight,
            self.conv1d.bias,
            activation=self.activation,
            conv_states=state,
            has_initial_state=metadata.has_initial_state,
            cache_indices=metadata.non_spec_state_indices_tensor,
            query_start_loc=metadata.non_spec_query_start_loc,
            metadata=metadata,
        ).T
        # Mixed batches put decode rows first and convolve the batch once.
        num_decode = metadata.num_decode_tokens
        if num_decode:
            self._decode_rows(
                conv[:num_decode],
                a[:num_decode],
                b[:num_decode],
                core_attn_out[:num_decode],
                metadata,
            )
        self._prefill_rows(
            conv[num_decode:],
            a[num_decode:num_tokens],
            b[num_decode:num_tokens],
            core_attn_out[num_decode:num_tokens],
            metadata,
            state,
            x,
        )

    def _prefill_rows(self, conv, a, b, out, metadata, state, x):
        # Checkpoint export needs the full pre-convolution batch.
        flash = self.gdn_prefill_backend == "flashinfer"
        q, k, v, g, beta = gdn.fused_post_conv_prep(
            conv_output=conv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=self.num_k_heads // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=flash,
            beta_scale=self.beta_scale,
        )
        indices = metadata.prefill_state_indices
        ssm = self.kv_cache[1]
        if flash:
            _, last = self._forward_flashinfer_prefill(
                q[None],
                k[None],
                v[None],
                g[None],
                beta[None],
                metadata,
                ssm_state=ssm,
                conv_state=state,
                conv_input=x,
                output=out,
            )
        elif metadata.checkpoint is not None:
            output, last = self._forward_triton_prefill_with_checkpoints(
                q[None],
                k[None],
                v[None],
                g[None],
                beta[None],
                metadata,
                ssm_state=ssm,
                conv_state=state,
                conv_input=x,
            )
        else:
            output, last = self.chunk_gated_delta_rule(
                q=q[None],
                k=k[None],
                v=v[None],
                g=g[None],
                beta=beta[None],
                initial_state=gdn.gather_initial_states(
                    ssm, indices, metadata.prefill_has_initial_state
                ),
                output_final_state=True,
                cu_seqlens=metadata.prefill_query_start_loc,
                chunk_indices=metadata.chunk_indices,
                chunk_offsets=metadata.chunk_offsets,
                use_qk_l2norm_in_kernel=False,
                aiter_prefill_metadata=metadata.aiter_prefill_metadata,
            )
        gdn.scatter_states(ssm, last, indices)
        if self.use_replayssm and self._plans_replayssm_decode:
            self._replayssm_ring_start.index_fill_(0, indices.long(), 0)
        if not flash:
            out = output.squeeze(0)

    def _decode_rows(self, x, a, b, out, metadata):
        indices = metadata.non_spec_state_indices_tensor
        if self.use_replayssm:
            return self._replayssm_decode(
                x.contiguous(),
                a,
                b,
                indices[: metadata.num_decodes],
                out.unsqueeze(1),
                metadata,
            )
        q, k, v = self.rearrange_mixed_qkv(x)
        decoded, _ = gdn.fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log,
            a=a,
            b=b,
            dt_bias=self.dt_bias,
            q=q,
            k=k,
            v=v,
            initial_state=self.kv_cache[1],
            inplace_final_state=True,
            cu_seqlens=metadata.non_spec_query_start_loc[: metadata.num_decodes + 1],
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
            beta_scale=self.beta_scale,
        )
        out.copy_(decoded.squeeze(0))

    def _update_conv(self, x, indices, *, validate_data):
        return ops.causal_conv1d_update(
            x,
            self._conv_state(),
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.activation,
            conv_state_indices=indices,
            validate_data=validate_data,
        )

    def _forward_core_decode_non_spec(
        self, mixed_qkv, b, a, core_attn_out, attn_metadata
    ):
        if not self._managed:
            return super()._forward_core_decode_non_spec(
                mixed_qkv, b, a, core_attn_out, attn_metadata
            )
        num_tokens = attn_metadata.num_actual_tokens
        indices = attn_metadata.non_spec_state_indices_tensor[:num_tokens]
        x = self._update_conv(mixed_qkv[:num_tokens], indices, validate_data=False)
        out = core_attn_out[:num_tokens].unsqueeze(1)
        if self.use_replayssm:
            return self._replayssm_decode(
                x, a[:num_tokens], b[:num_tokens], indices, out, attn_metadata
            )
        gdn.fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=x,
            a=a[:num_tokens],
            b=b[:num_tokens],
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=self.kv_cache[1],
            out=out,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
