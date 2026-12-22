# Copyright (c) 2026 BAAI. All rights reserved.
"""Initialize FL before upstream model construction."""


def _initialize_fl_runtime(rank: int) -> None:
    from vllm_fl.components import register_components
    from vllm_fl.dispatch.backends.flaggems.runtime import enable_aten_ops

    register_components()
    enable_aten_ops(rank)
