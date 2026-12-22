# SPDX-License-Identifier: Apache-2.0
"""Register component kernels and load optional device libraries lazily."""

from functools import cache
from importlib import import_module
from importlib.util import find_spec

from .types import BackendImplKind, BackendPriority, OpImpl


@cache
def _module(name):
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name and (name == error.name or name.startswith(error.name + ".")):
            return None
        raise


def _flagos(module, symbol, check, adapt=None):
    # Keep optional libraries lazy. Missing symbols exclude a candidate before
    # launch. Adapters only translate the selected kernel's calling convention.
    def supports(*args, **kwargs):
        return callable(getattr(_module(module), symbol, None)) and check(
            *args, **kwargs
        )

    def launch(*args, **kwargs):
        kernel = getattr(_module(module), symbol)
        if adapt is None:
            return kernel(*args, **kwargs)
        return adapt(kernel, *args, **kwargs)

    return launch, supports


def providers():
    from . import gdn, ihc, ple, qsa

    for group, impl_id in (
        (gdn, "flagos.gdn"),
        (ihc, "flagos.ihc"),
        (ple, "flagos.ple"),
        (qsa, "flagos.qsa"),
    ):
        for op, native, optimized in group.providers():
            yield op, native, optimized, impl_id


def register_builtins(registry):
    available = find_spec("flaggems_vllm") is not None
    for op, native, (optimized, supports), impl_id in providers():
        registry.register_impl(
            OpImpl(
                op,
                "upstream.vllm",
                BackendImplKind.REFERENCE,
                native,
                priority=BackendPriority.REFERENCE,
            )
        )
        if available:
            registry.register_impl(
                OpImpl(
                    op,
                    impl_id,
                    BackendImplKind.DEFAULT,
                    optimized,
                    priority=BackendPriority.DEFAULT,
                    supports=supports,
                )
            )
