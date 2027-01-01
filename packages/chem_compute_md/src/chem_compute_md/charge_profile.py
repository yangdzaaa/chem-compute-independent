"""Planar charge moments from explicitly mapped force-field charges."""

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray

from chem_compute_md.time_statistics import aligned_times, elapsed_blocks


def processed_topology(options: JsonDict, top: Path) -> Callable[[], None]:
    """Load only an explicitly bound static GRO/TOP pair, not XDR metadata."""
    from .trajectory_stream import _identity
    from .trr_current import _charges

    spec = options["charge_profile"]
    ref = spec["processed_top"]
    if set(spec) - {"processed_top", "electrode_atoms"} or ref.get("same_atom_order") is not True:
        raise ValueError(
            "confirm XTC/TRR atom order and use processed_top without other charge inputs"
        )
    if (
        options.get("detail", "full") not in ("density", "full")
        or "aimd" in options
        or "native" in options
        or "topology" not in options
        or any(
            Path(name).suffix.lower() not in (".xtc", ".trr")
            for group in [options, *options.get("replicas", [])]
            for name in group["paths"]
        )
    ):
        raise ValueError(
            "processed_top requires GRO and complete XTC/TRR atom order for interface analysis"
        )
    for group in [options, *options.get("replicas", [])]:
        digest = group.get("gromacs_binding", {}).get("processed_top_sha256")
        if digest is not None and digest != ref["topology_sha256"]:
            raise ValueError("processed_top differs from the collected GROMACS seed binding")
    gro = Path(options["topology"])
    stamps = _identity(gro), _identity(top)
    q, info = _charges(gro, top, positions_only=True)
    if any(info[k] != ref[k] for k in ("coordinate_sha256", "topology_sha256")):
        raise ValueError("processed_top GRO or TOP SHA-256 mismatch")
    evidence = {
        k: info[k] for k in ("coordinate_sha256", "topology_sha256", "particles", "system_sha256")
    }
    evidence.update(
        ordered_charges_sha256=hashlib.sha256(np.asarray(q, dtype="<f8")).hexdigest(),
        scope="Static force-field charges in GRO/TOP order. XTC/TRR order confirmed by caller, not verified by atom labels. No frame-dependent charge response.",
    )
    if info.get("virtual_sites"):
        evidence["virtual_sites"] = info["virtual_sites"]
        evidence["scope"] += (
            " Includes recorded virtual-site coordinates. No site construction, "
            "geometric verification or inference of velocities."
        )
    options["charge_profile"] = dict(
        charges_e=q.tolist(),
        source_ref="processed_top:" + info["topology_sha256"],
        fixed_charge_source=evidence,
        **({"electrode_atoms": spec["electrode_atoms"]} if "electrode_atoms" in spec else {}),
    )

    def verify() -> None:
        if stamps != (_identity(gro), _identity(top)):
            raise ValueError("processed_top inputs changed during analysis")

    return verify


def measured_lammps_charges(
    spec: JsonDict,
    records: list[NDArray[np.float64]],
    ids: list[int],
    times: NDArray[np.float64],
    first: int,
    interval: int,
    engine: str,
) -> JsonDict:
    """The native reader has verified IDs and overlaps before discard/stride."""
    if not records or len(records) * len(ids) > 1_000_000:
        raise ValueError("require retained LAMMPS q values for at most one million atom frames")
    values = np.asarray(records, dtype="<f8")
    digest = hashlib.sha256(json.dumps([engine, ids, first, interval]).encode())
    digest.update(np.ascontiguousarray(times, dtype="<f8"))
    digest.update(values)
    return dict(
        source_ref="lammps_q:" + digest.hexdigest(),
        charges_e=values[0],
        time_dependent=dict(atom_indices=range(len(ids)), time_ps=times, charges_e=values),
        lammps_q_source=dict(
            engine=engine,
            unit="e",
            first_step=first,
            step_interval=interval,
            particles=len(ids),
            frames=len(records),
            sorted_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            ordered_charges_sha256=hashlib.sha256(values).hexdigest(),
            scope="Recorded dump q in ascending atom ID order on retained frames. Units and timing use the declared native grid; optional ITEM: UNITS and TIME checked where present. Not a fixed-charge current or a validated charge model.",
        ),
        **({"electrode_atoms": spec["electrode_atoms"]} if "electrode_atoms" in spec else {}),
    )


def charge_vector(spec, atoms):
    values = np.asarray(spec["charges_e"], dtype=float)
    source = spec["source_ref"]
    if values.shape != (atoms,) or not np.isfinite(values).all() or not source.strip():
        raise ValueError(
            "charge_profile requires one finite charge per topology atom and a source reference"
        )
    return values


def electrode_mask(spec, atoms):
    indices = spec.get("electrode_atoms")
    if indices is None:
        return None
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(index) is not int or not 0 <= index < atoms for index in indices)
    ):
        raise ValueError("electrode_atoms requires distinct zero-based topology indices")
    mask = np.zeros(atoms, dtype=bool)
    mask[indices] = True
    return mask


def charge_moments(z, edges, area, charges, electrode=None, *, dynamic=None):
    layers = len(edges) - 1
    charge = np.empty((len(z), layers))
    if electrode is not None:
        electrode_charge = np.empty_like(charge)
        electrode_count = np.empty_like(charge)
    tile = max(1, 250_000 // z.shape[1])
    for start in range(0, len(z), tile):
        samples = z[start : start + tile]
        bins = np.searchsorted(edges, samples, side="right") - 1
        bins[samples == edges[-1]] = layers - 1
        frame, atom = np.nonzero((bins >= 0) & (bins < layers))
        keys = frame * layers + bins[frame, atom]
        weights = charges[atom]
        if dynamic is not None:
            columns, series = dynamic
            affected = columns[atom] >= 0
            weights[affected] = series[start + frame[affected], columns[atom[affected]]]
        charge[start : start + len(samples)] = np.bincount(
            keys, weights=weights, minlength=len(samples) * layers
        ).reshape(len(samples), layers)
        if electrode is not None:
            electrode_rows = electrode[atom]
            length = len(samples) * layers
            take = slice(start, start + len(samples))
            electrode_charge[take] = np.bincount(
                keys[electrode_rows], weights=weights[electrode_rows], minlength=length
            ).reshape(len(samples), layers)
            electrode_count[take] = np.bincount(keys[electrode_rows], minlength=length).reshape(
                len(samples), layers
            )
    areal = charge / area[:, None]
    cumulative = np.cumsum(areal, axis=1)
    moments = [areal / np.diff(edges), cumulative, charge]
    if electrode is not None:
        moments.extend((electrode_charge / area[:, None], electrode_count))
    return np.stack(moments, axis=1)


def _compensation(spec, cumulative, moments):
    electrode, occupation = moments
    in_range = math.fsum(occupation)
    electrode_areal = math.fsum(electrode)
    other_areal = float(cumulative[-1]) - electrode_areal
    fully_counted = math.isclose(in_range, len(spec["electrode_atoms"]), rel_tol=0, abs_tol=1e-8)
    status = (
        "electrode_crosses_integration_boundary"
        if not fully_counted
        else "zero_mean_electrode_charge"
        if abs(electrode_areal) <= 1e-12
        else "descriptive"
    )
    return dict(
        electrode_atom_indices=spec["electrode_atoms"],
        mean_electrode_atoms_in_range=in_range,
        electrode_e_nm2=electrode_areal,
        other_e_nm2=other_areal,
        compensation_fraction=-other_areal / electrode_areal if status == "descriptive" else None,
        status=status,
        definition="Opposite signed mean charge per instantaneous area from all other atoms inside the supplied slab, divided by the equivalent mean for the selected electrode.",
    )


def describe_charge(spec, charges, edges, mean, *, net_charge=None):
    total = math.fsum(charges) if net_charge is None else float(net_charge)
    density, cumulative, charge = mean[:3]
    return dict(
        source_ref=spec["source_ref"],
        **(
            {"fixed_charge_source": spec["fixed_charge_source"]}
            if "fixed_charge_source" in spec
            else {}
        ),
        **({"lammps_q_source": spec["lammps_q_source"]} if "lammps_q_source" in spec else {}),
        net_cell_charge_e=total,
        cell_neutral=abs(total) <= 1e-6,
        neutrality_tolerance_e=1e-6,
        mean_charge_in_range_e=float(charge.sum()),
        mean_charge_outside_range_e=float(total - charge.sum()),
        density_e_nm3=density.tolist(),
        cumulative_e_nm2=np.r_[0, cumulative].tolist(),
        integration_edges_nm=list(edges),
        normal_definition="a cross b, relative to the selected compact surface",
        integration_definition="Instantaneous slab volumes. Cumulative charge starts at zero at the first supplied edge and integrates charge per instantaneous area.",
        observable="charge density and areal charge",
        **({"compensation": _compensation(spec, cumulative, mean[3:])} if len(mean) > 3 else {}),
    )


def _dynamic_charges(spec, charges, times, single):
    if times is None:
        raise ValueError("time-dependent electrode charges require frame time evidence")
    indices = spec["atom_indices"]
    series = np.asarray(spec["charges_e"], dtype=float)
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < len(charges) for i in indices)
        or series.shape != (len(times), len(indices))
        or series.size > 1_000_000
        or not np.isfinite(series).all()
    ):
        raise ValueError("Time-dependent charges require finite, frame-aligned topology columns")
    source_times = np.asarray(spec["time_ps"], dtype=float)
    if not aligned_times(source_times, times, single=single, atol=1e-7):
        raise ValueError("Time-dependent charge timestamps must match the retained frames")
    columns = np.full(len(charges), -1, dtype=int)
    columns[indices] = np.arange(len(indices))
    net = math.fsum(charges[columns < 0]) + np.sum(series, axis=1)
    return (columns, series), net


def analyze_charge(
    spec,
    z,
    edges,
    area,
    block,
    times=None,
    joint=None,
    contact=None,
    *,
    frame_times=None,
    single=False,
):
    charges = charge_vector(spec, z.shape[1])
    dynamic, net = None, None
    evidence = spec.get("time_dependent")
    if evidence is not None:
        dynamic, net = _dynamic_charges(evidence, charges, frame_times, single)
    frames = charge_moments(
        z, edges, area, charges, electrode_mask(spec, len(charges)), dynamic=dynamic
    )
    blocks = frames.reshape(-1, block, *frames.shape[1:]).mean(axis=1)
    result = describe_charge(
        spec,
        charges,
        edges,
        blocks.mean(axis=0),
        net_charge=net.mean() if net is not None else None,
    )
    spread = blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))
    result["density_block_sem_e_nm3"] = spread[0].tolist()
    result["cumulative_block_sem_e_nm2"] = np.r_[0, spread[1]].tolist()
    if times is not None:
        integral = elapsed_blocks(times, frames.reshape(len(frames), -1), len(blocks))
        mean = integral.mean(axis=0).reshape(frames.shape[1:])
        elapsed_net = np.average(net[:-1], weights=np.diff(times)) if net is not None else None
        result["elapsed"] = describe_charge(spec, charges, edges, mean, net_charge=elapsed_net)
        if joint is not None:
            joint["elapsed"]["charge_source_ref"] = spec["source_ref"]
            for row, moments in zip(
                joint["elapsed"]["blocks"], integral.reshape(blocks.shape), strict=True
            ):
                density, cumulative, charge = moments[:3]
                row.update(
                    charge_density_e_nm3=density.tolist(),
                    cumulative_charge_e_nm2=np.r_[0, cumulative].tolist(),
                    mean_charge_in_range_e=float(charge.sum()),
                )
                if len(moments) > 3:
                    row["charge_compensation"] = _compensation(spec, cumulative, moments[3:])
            if contact is not None:
                from chem_compute_md.contact_exposure import attach_contact_blocks

                values, cutoff = contact
                conditioned_charge = frames[:, :1] * values[:, 1:2]
                attach_contact_blocks(
                    joint["elapsed"],
                    times,
                    np.concatenate((values, conditioned_charge), axis=1),
                    cutoff,
                    spec["source_ref"],
                )
    if net is not None:
        neutral = bool(np.all(np.abs(net) <= result["neutrality_tolerance_e"]))
        result["cell_neutral"] = neutral
        if "elapsed" in result:
            result["elapsed"]["cell_neutral"] = neutral
        result["time_dependent_charge"] = dict(
            **(
                dict(all_atoms=True)
                if "lammps_q_source" in spec
                else dict(atom_indices=evidence["atom_indices"])
            ),
            max_abs_net_cell_charge_e=float(np.abs(net).max()),
            net_cell_charge_range_e=[float(net.min()), float(net.max())],
            frame_count=len(net),
            frame_time_range_ps=frame_times[[0, -1]].tolist(),
            alignment="matched_retained_frame_times",
            scientific_qualification_passed=False,
        )
    return result


def integrate_charge(state, frames, times):
    frame_sum = frames.sum(axis=0)
    integral = np.einsum("f,frb->rb", np.diff(times), frames[:-1])
    if state:
        frame_sum += np.asarray(state["sum"])
        integral += np.asarray(state["integral"])
        integral += (times[0] - state["last_time"]) * np.asarray(state["last"])
    state.update(
        sum=frame_sum.tolist(),
        integral=integral.tolist(),
        last=frames[-1].tolist(),
        last_time=float(times[-1]),
    )
