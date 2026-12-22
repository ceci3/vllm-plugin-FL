# SPDX-License-Identifier: Apache-2.0
"""Ascend batch metadata for the legacy FL runner."""


def valid_token_counts(req_ids, scheduled, draft_tokens):
    valid = scheduled.copy()
    for index, req_id in enumerate(req_ids):
        valid[index] -= len(draft_tokens.get(req_id, ()))
    return valid


def pad_query_start_loc_for_fia(
    arange_np,
    uniform_decode_query_len,
    query_start_loc,
    num_tokens_padded: int,
    num_reqs: int,
    batch_desc_num_reqs: int | None = None,
) -> int:
    """Pad FIA query starts for FULL_DECODE_ONLY decode/capture batches."""
    num_reqs_padded = (
        batch_desc_num_reqs if batch_desc_num_reqs is not None else num_reqs
    )

    if num_tokens_padded == num_reqs_padded * uniform_decode_query_len:
        assert num_reqs <= num_reqs_padded
        last_loc = query_start_loc.np[num_reqs]
        query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1] = (
            arange_np[1 : num_reqs_padded + 1 - num_reqs] * uniform_decode_query_len
            + last_loc
        )
    else:
        assert num_reqs == num_reqs_padded
        if query_start_loc.np[num_reqs_padded] < num_tokens_padded:
            query_start_loc.np[num_reqs_padded + 1] = num_tokens_padded
            num_reqs_padded += 1

    query_start_loc.copy_to_gpu()
    return num_reqs_padded
