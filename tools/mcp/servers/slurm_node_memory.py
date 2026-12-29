"""Compare explicit Slurm requests with configured RealMemory, never with OS FreeMem."""

from __future__ import annotations

import math
from typing import NamedTuple

from chem_compute_ops.project_authorization_scope import parse_resource_memory_mb
from chem_mcp_shared import JsonDict

MEMORY_EXCEEDED = "node_memory_request_exceeds_real_memory"


class NodeMemory(NamedTuple):
    mib: float | None
    per_cpu: bool

    def total(self, cpus: int) -> float | None:
        if not self.per_cpu:
            return self.mib
        if not cpus or self.mib is None:
            raise ValueError("memory_per_cpu_requires_cpu_count")
        total = self.mib * cpus
        if not math.isfinite(total):
            raise ValueError("invalid_memory")
        return total

    def check(self, row: JsonDict, cpus: int) -> JsonDict:
        requested = self.total(cpus)
        capacity = row.get("slurm_real_memory_mib")
        if type(capacity) is not int or capacity <= 0:
            capacity = None
        if requested is None:
            status = "not_requested"
        elif capacity is None:
            status = "unknown"
        elif requested > capacity:
            status = "insufficient"
        else:
            status = "within_capacity"
        return {
            "memory_capacity": status,
            "requested_memory_mib_per_node": requested,
            "slurm_real_memory_mib": capacity,
        }


def node_memory_request(resources: JsonDict) -> NodeMemory:
    """Re-use authorization units, including sub-MiB requests without truncation."""
    values = {}
    for key in ("mem", "memory", "mem_per_cpu"):
        if key in resources:
            value = parse_resource_memory_mb(resources[key])
            if not value or not math.isfinite(value):
                raise ValueError("invalid_memory")
            values[key] = value
    if "mem_per_cpu" in values and len(values) > 1:
        raise ValueError("conflicting_memory_modes")
    if len(set(values.values())) > 1:
        raise ValueError("conflicting_memory_aliases")
    return NodeMemory(next(iter(values.values()), None), "mem_per_cpu" in values)
