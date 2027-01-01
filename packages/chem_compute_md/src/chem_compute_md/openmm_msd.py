"""Compact molecular self-MSD handoff from a resolved, unbiased GRO/TOP run."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from .openmm_run import OpenMMProtocol


class MolecularMSD(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    molecule_type: str = Field(min_length=1, description="Exact TOP moleculetype, not residue name")
    block_frames: int = Field(ge=2)
    msd_block_max_lag_frames: int = Field(ge=1, le=64)
    fit_ps: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Descriptive mean-slope and log-log diagnostics only, not a diffusion coefficient",
    )

    def prepare(
        self, prepared: tuple[Any, Any, str], topology: JsonDict, protocol: OpenMMProtocol
    ) -> JsonDict:
        """Check all occurrences against resolved masses, bonds and constrained pairs."""
        import numpy as np

        from .online import _fit_mask, analysis_times

        groups = [b for b in topology["atom_blocks"] if b["name"] == self.molecule_type]
        if not groups:
            raise ValueError(f"no TOP molecule type {self.molecule_type!r}")
        frames = protocol.production_steps // protocol.output_stride
        count = sum(b["count"] for b in groups)
        lag = self.msd_block_max_lag_frames
        if not lag < self.block_frames <= frames or self.block_frames * count > 16384:
            raise ValueError(
                "require lag < block_frames <= production frames and at most 16384 "
                "mass centers per block"
            )
        comparison: JsonDict = dict(basis="nonaffine", component="total")
        if self.fit_ps is not None:
            if not 0 <= self.fit_ps[0] < self.fit_ps[1]:
                raise ValueError("require increasing nonnegative fit_ps")
            dt = protocol.dt_ps * protocol.output_stride
            steps = np.arange(1, lag + 1, dtype=np.int64) * protocol.output_stride
            times = analysis_times(steps, dict(dt_ps=protocol.dt_ps), relative=True)
            _fit_mask(times, dt, self.fit_ps, verified=True)
            comparison["fit_ps"] = self.fit_ps

        templates = self.resolved_templates(prepared, groups)
        return dict(
            detail="msd",
            block_frames=self.block_frames,
            msd_block_max_lag_frames=lag,
            msd_comparison=comparison,
            molecule_blocks=templates,
        )

    @staticmethod
    def resolved_templates(prepared: tuple[Any, Any, str], groups: list[JsonDict]) -> list[JsonDict]:
        """Resolve a single TOP molecule type in all its ordered blocks, including constraints."""
        from openmm import XmlSerializer, unit  # type: ignore[import-untyped]

        from .interface import _molecule_graphs
        from .msd_sites import expand_blocks

        _, top, xml = prepared
        system = XmlSerializer.deserialize(xml)
        owner: dict[int, int] = {}
        pairs: dict[int, set[tuple[int, int]]] = {}
        for group in groups:
            size = group["atoms_per_molecule"]
            for index in range(group["start_index"], group["stop_exclusive"], size):
                pairs[index] = set()
                owner.update(dict.fromkeys(range(index, index + size), index))

        def add_pair(a: int, b: int) -> None:
            start = owner.get(a)
            if start != owner.get(b):
                raise ValueError("bond or constraint crosses requested TOP molecule boundary")
            if start is not None:
                pairs[start].add((min(a, b) - start, max(a, b) - start))

        for a, b in top.topology.bonds():
            add_pair(a.index, b.index)
        for i in range(system.getNumConstraints()):
            a, b, _ = system.getConstraintParameters(i)
            add_pair(a, b)

        templates: list[JsonDict] = []
        for group in groups:
            size = group["atoms_per_molecule"]
            first = group["start_index"]
            for index in range(first, group["stop_exclusive"], size):
                masses = []
                virtual = []
                for i in range(index, index + size):
                    mass = system.getParticleMass(i).value_in_unit(unit.dalton)
                    if mass == 0 and system.isVirtualSite(i):
                        site = system.getVirtualSite(i)
                        if any(
                            owner.get(site.getParticle(k)) != index
                            for k in range(site.getNumParticles())
                        ):
                            raise ValueError("virtual site uses atoms outside its TOP molecule")
                        virtual.append(i - index)
                    else:
                        masses.append(mass)
                # Keep the original TOP offsets. A massless site contributes
                # neither a COM weight nor a bridge between real fragments.
                bonds = [
                    [a, b] for a, b in sorted(pairs[index]) if a not in virtual and b not in virtual
                ]
                template = dict(
                    name=group["name"],
                    start_index=first,
                    count=group["count"],
                    masses_da=masses,
                    bonds=bonds,
                )
                if virtual:
                    template["virtual_sites_local"] = virtual
                if index == first:
                    templates.append(template)
                if any(
                    template.get(key) != templates[0].get(key)
                    for key in ("masses_da", "bonds", "virtual_sites_local")
                ):
                    raise ValueError("inconsistent molecular masses or bonds for same TOP type")
        # Validate connectivity, including constraint-only waters, once per type.
        example = dict(templates[0], count=1, start_index=0)
        atoms = len(example["masses_da"]) + len(example.get("virtual_sites_local", []))
        next(_molecule_graphs(expand_blocks([example], atoms), atoms))
        return templates


def template_binding(blocks: list[JsonDict], ensemble: str, topology: str) -> str:
    """Bind the resolved TOP templates to the ensemble and actual GRO atom order."""
    from .trajectory_state import json_state_numbers

    source = json_state_numbers([ensemble, topology, blocks])
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def analysis_inputs(plan: JsonDict, runs: list[JsonDict]) -> JsonDict:
    """All seeds have the same resolved TOP, clock, and complete production schedule."""
    first, *others = [run["interface_inputs"] for run in runs]
    inputs: JsonDict = first | plan
    inputs["molecule_blocks_sha256"] = template_binding(
        plan["molecule_blocks"],
        first["openmm_binding"]["ensemble_sha256"],
        runs[0]["input_identity"]["coordinate_sha256"],
    )
    if others:
        inputs["replicas"] = [
            {k: row[k] for k in ("seed", "paths", "expected_last_step", "openmm_binding")}
            for row in others
        ]
    return inputs


def block_review(plan: JsonDict, protocol: OpenMMProtocol) -> JsonDict:
    """An explicit second pass; do not duplicate the segment paths or rerun dynamics."""
    comparison = plan["msd_comparison"].copy()
    fit = comparison.pop("fit_ps")
    frames = protocol.production_steps // protocol.output_stride
    count, pending = divmod(frames, plan["block_frames"])
    return dict(
        server="md-analysis",
        tool="md_analysis_interface",
        base_arguments="analysis_inputs",
        overrides=dict(msd_comparison=comparison, msd_directional=dict(fit_ps=fit)),
        complete_blocks_per_seed=count,
        pending_frames_per_seed=pending,
        block_interval_support="conditional_on_independence"
        if count > 1
        else "insufficient_blocks",
        scope=(
            "Optional: shallow-merge overrides into analysis_inputs to reread the saved frames "
            "and fit within blocks, without resume_state. Inspect msd_comparison.fit_handoff "
            "if present. Neither slope nor candidate establishes diffusion. Check log-log "
            "exponents, equilibrium, lag sensitivity and independence separately."
        ),
    )
