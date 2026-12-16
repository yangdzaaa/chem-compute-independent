"""Planar charge moments from explicitly mapped force-field charges."""

import math

import numpy as np

from chem_compute_md.time_statistics import elapsed_blocks


def charge_vector(spec, atoms):
    values = np.asarray(spec["charges_e"], dtype=float)
    source = spec["source_ref"]
    if values.shape != (atoms,) or not np.isfinite(values).all() or not source.strip():
        raise ValueError(
            "charge_profile requires one finite charge per topology atom and a source reference"
        )
    return values


def charge_moments(z, edges, area, charges):
    layers = len(edges) - 1
    charge = np.empty((len(z), layers))
    tile = max(1, 250_000 // z.shape[1])
    for start in range(0, len(z), tile):
        samples = z[start : start + tile]
        bins = np.searchsorted(edges, samples, side="right") - 1
        bins[samples == edges[-1]] = layers - 1
        frame, atom = np.nonzero((bins >= 0) & (bins < layers))
        keys = frame * layers + bins[frame, atom]
        charge[start : start + len(samples)] = np.bincount(
            keys, weights=charges[atom], minlength=len(samples) * layers
        ).reshape(len(samples), layers)
    areal = charge / area[:, None]
    cumulative = np.cumsum(areal, axis=1)
    return np.stack((areal / np.diff(edges), cumulative, charge), axis=1)


def describe_charge(spec, charges, edges, mean):
    total = math.fsum(charges)
    density, cumulative, charge = mean
    return dict(
        source_ref=spec["source_ref"],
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
    )


def analyze_charge(spec, z, edges, area, block, times=None, joint=None, contact=None):
    charges = charge_vector(spec, z.shape[1])
    frames = charge_moments(z, edges, area, charges)
    blocks = frames.reshape(-1, block, *frames.shape[1:]).mean(axis=1)
    result = describe_charge(spec, charges, edges, blocks.mean(axis=0))
    spread = blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))
    result["density_block_sem_e_nm3"] = spread[0].tolist()
    result["cumulative_block_sem_e_nm2"] = np.r_[0, spread[1]].tolist()
    if times is not None:
        integral = elapsed_blocks(times, frames.reshape(len(frames), -1), len(blocks))
        mean = integral.mean(axis=0).reshape(frames.shape[1:])
        result["elapsed"] = describe_charge(spec, charges, edges, mean)
        if joint is not None:
            joint["elapsed"]["charge_source_ref"] = spec["source_ref"]
            for row, moments in zip(
                joint["elapsed"]["blocks"], integral.reshape(blocks.shape), strict=True
            ):
                density, cumulative, charge = moments
                row.update(
                    charge_density_e_nm3=density.tolist(),
                    cumulative_charge_e_nm2=np.r_[0, cumulative].tolist(),
                    mean_charge_in_range_e=float(charge.sum()),
                )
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
