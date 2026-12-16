"""Time-weighted co-exposure and contact-conditioned layer observables."""

import numpy as np

from chem_compute_md.layer_pairs import nullable
from chem_compute_md.time_statistics import elapsed_blocks


def contact_moments(c_xyz, n_xyz, cell, bins, area, edges, cutoff, vectors, charge_density=None):
    """Count MIC pairs belonging to the same layer and build ratio-estimator moments."""
    layer_count = len(edges) - 1
    c_count = c_xyz.shape[1]
    n_count = n_xyz.shape[1]
    pair_count = c_count * n_count
    if not 0 < cutoff <= 0.5 / np.linalg.norm(np.linalg.inv(cell), axis=1).max():
        raise ValueError(
            "joint_contact_nm must be positive and within half the shortest cell height"
        )
    layers_c, layers_n = bins[:, :c_count], bins[:, c_count:]
    populations = []
    for layers in (layers_c, layers_n):
        frame, atom = np.nonzero((layers >= 0) & (layers < layer_count))
        index = frame * layer_count + layers[frame, atom]
        populations.append(
            np.bincount(index, minlength=len(cell) * layer_count).reshape(-1, layer_count)
        )
    c, n = populations
    pairs = np.zeros_like(c)
    batch = max(1, 32768 // pair_count)
    for start in range(0, len(cell), batch):
        rows = slice(start, start + batch)
        for first in range(0, pair_count, 32768):
            ids = np.arange(first, min(first + 32768, pair_count))
            c_ids, n_ids = ids // n_count, ids % n_count
            c_layer, n_layer = layers_c[rows, c_ids], layers_n[rows, n_ids]
            colocated = (c_layer == n_layer) & (c_layer >= 0) & (c_layer < layer_count)
            if not np.any(colocated):
                continue
            delta = vectors(c_xyz[rows, c_ids] - n_xyz[rows, n_ids], cell[rows])
            frames, hits = np.nonzero(colocated & (np.sum(delta**2, axis=-1) <= cutoff**2))
            index = frames * layer_count + c_layer[frames, hits]
            pairs[rows] += np.bincount(index, minlength=pairs[rows].size).reshape(pairs[rows].shape)
    contact = pairs > 0
    volume = 0.602214076 * area[:, None] * np.diff(edges)
    moments = [
        (c > 0) & (n > 0),
        contact,
        pairs,
        c * contact,
        c * contact / volume,
        n * contact / volume,
    ]
    if charge_density is not None:
        moments.append(charge_density * contact)
    return np.stack(moments, axis=1)


def integrate_contact(state, values, time):
    integral = np.einsum("f,fdb->db", np.diff(time), values[:-1])
    if state:
        integral += np.asarray(state["integral"])
        integral += (time[0] - state["last_time"]) * np.asarray(state["last"])
    state.update(integral=integral.tolist(), last_time=float(time[-1]), last=values[-1].tolist())


def _ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator > 0,
    )


def describe_contact(integral, cutoff, source=None, blocks=None):
    total = np.asarray(integral)
    measures = {
        "contact_given_coexposure": (1, 0),
        "coordination_during_contact": (2, 3),
        "C_mean_during_contact_mol_L": (4, 1),
        "N_mean_during_contact_mol_L": (5, 1),
    }
    if source is not None:
        measures["charge_density_during_contact_e_nm3"] = (6, 1)
    result = dict(
        cutoff_nm=cutoff,
        coexposure_time_ps=total[0].tolist(),
        contact_time_ps=total[1].tolist(),
        charge_source_ref=source,
        definition="Selected C and N in the same layer; 3D minimum-image distance. Left-held time. "
        "Coordination divides contacting pair-time by all selected C atom-time in contact-positive layer observations.",
    )
    for key, (numerator, denominator) in measures.items():
        result[key] = nullable(_ratio(total[numerator], total[denominator]))
        if blocks is not None:
            omit = _ratio(
                total[numerator] - blocks[:, numerator], total[denominator] - blocks[:, denominator]
            )
            result[key + "_block_jackknife_sem"] = nullable(
                np.sqrt(len(blocks) - 1) * omit.std(axis=0)
            )
    if blocks is not None:
        result["contact_supporting_blocks"] = np.count_nonzero(blocks[:, 1] > 0, axis=0).tolist()
        result["uncertainty"] = (
            "Delete one equal-duration block; requires supporting exposure after every omission and independent blocks"
        )
    return result


def attach_contact_blocks(elapsed, times, values, cutoff, source):
    rows = elapsed["blocks"]
    block_values = elapsed_blocks(times, values.reshape(len(times), -1), len(rows))
    integrals = block_values.reshape(-1, *values.shape[1:]) * elapsed["block_duration_ps"]
    elapsed["contact"] = describe_contact(integrals.sum(axis=0), cutoff, source, integrals)
    for row, integral in zip(rows, integrals, strict=True):
        row["contact"] = describe_contact(integral, cutoff, source)
