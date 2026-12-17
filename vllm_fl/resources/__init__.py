# SPDX-License-Identifier: Apache-2.0
"""Model-local scratch shared by sequential layers during construction."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SharedBuffer:
    tensor: torch.Tensor | None
    layers: frozenset[int]

    def for_layer(self, index: int) -> torch.Tensor | None:
        return self.tensor if index in self.layers else None
