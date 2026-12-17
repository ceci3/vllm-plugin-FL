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


class ComponentFactory:
    """Load the components required by a layer from its model catalog."""

    def __init__(self, backends: Iterable[Backend]):
        self._entries = {}
        for backend in backends:
            key = backend.component
            if key in self._entries:
                raise ValueError(f"Duplicate backend for {key}")
            self._entries[key] = backend

    def bind(self, spec: LayerSpec) -> dict[str, Backend]:
        bindings = {}
        for component in spec.components():
            entry = self._entries.get(component)
            if entry is None:
                raise ValueError(f"Layer {spec.index}: no {component} backend")
            bindings[component] = entry
        return bindings

    def build(self, spec: LayerSpec) -> dict[str, type]:
        """Load only selected implementations, once at layer construction."""
        bindings = self.bind(spec)
        logger.debug(
            "FL layer=%d backends=%s",
            spec.index,
            [entry.name for entry in bindings.values()],
        )
        return {key: entry.load() for key, entry in bindings.items()}
