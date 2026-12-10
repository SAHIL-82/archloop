"""Hook for the memory hierarchy. Phase 3 plugs in an L1/L2/SLC/DRAM model here."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MemoryAccess:
    extra_latency: int  # cycles beyond the profile's L1 load-to-use latency
    level: str


class MemoryOracle(Protocol):
    def access(self, *, static_index: int, iteration: int, bytes: int, is_store: bool, cycle: int) -> MemoryAccess:
        """Called once, when a load or store issues. Addresses are not modelled yet."""


class IdealL1Oracle:
    """Every access hits L1."""

    def access(self, *, static_index: int, iteration: int, bytes: int, is_store: bool, cycle: int) -> MemoryAccess:
        return MemoryAccess(0, "L1")
