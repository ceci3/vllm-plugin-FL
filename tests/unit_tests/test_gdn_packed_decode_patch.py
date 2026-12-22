# SPDX-License-Identifier: Apache-2.0
from vllm_fl.dispatch.backends import gdn_packed
from vllm_fl.dispatch.backends.upstream import component_ops


def _vulnerable_kernel():
    beta_val = "tl.sigmoid(b_val).to(b.dtype.element_ty).to(tl.float32)"
    return beta_val


def _fixed_kernel():
    beta_val = "tl.sigmoid(b_val)"
    return beta_val


def test_fp32_needed_only_for_rounded_beta():
    assert gdn_packed.needs_fp32_beta(_vulnerable_kernel)
    assert not gdn_packed.needs_fp32_beta(_fixed_kernel)


def test_registration_preserves_upstream_kernel():
    from vllm.third_party.flash_linear_attention.ops import fused_recurrent as fla

    original = fla.fused_recurrent_gated_delta_rule_packed_decode_kernel
    impl = dict(component_ops())["fl_gdn_packed_decode"]
    assert (impl is gdn_packed.packed_decode) == gdn_packed.needs_fp32_beta(original)
    assert fla.fused_recurrent_gated_delta_rule_packed_decode_kernel is original
