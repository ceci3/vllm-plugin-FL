# SPDX-License-Identifier: Apache-2.0
"""Resolve only the components a layer uses, before allocating parameters."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LayerSpec:
    index: int
    attention: str
    ffn: str
    hc: str
    ple_index: Optional[int] = None

    def components(self) -> tuple[str, ...]:
        required = (self.attention, self.ffn, self.hc)
        return required if self.ple_index is None else (*required, "ple")


@dataclass(frozen=True)
class Backend:
    component: str
    name: str
    load: Callable[[], type]
    vendor: Optional[str] = None


class ComponentFactory:
    """A model-local catalog. Vendor overrides take precedence over defaults."""

    def __init__(self, backends: Iterable[Backend]):
        self._entries = {}
        for backend in backends:
            key = (backend.component, backend.vendor)
            if key in self._entries:
                raise ValueError(f"Duplicate backend for {key}")
            self._entries[key] = backend

    def bind(self, spec: LayerSpec, vendor: str) -> dict[str, Backend]:
        bindings = {}
        for component in spec.components():
            entry = self._entries.get((component, vendor))
            if entry is None:
                entry = self._entries.get((component, None))
            if entry is None:
                raise ValueError(
                    f"Layer {spec.index}: no {component} backend for {vendor}"
                )
            bindings[component] = entry
        return bindings

    def build(self, spec: LayerSpec, vendor: str) -> dict[str, type]:
        """Load only selected implementations, once at layer construction."""
        bindings = self.bind(spec, vendor)
        logger.debug(
            "FL layer=%d vendor=%s backends=%s",
            spec.index,
            vendor,
            [entry.name for entry in bindings.values()],
        )
        return {key: entry.load() for key, entry in bindings.items()}
