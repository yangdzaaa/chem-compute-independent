"""Screening of isolated isotope shifts in supplied or archived normal modes."""


def stretch_review(left_peaks, spec):
    """Screen isolated bond stretches, never pair by frequency or by sorted index."""
    import numpy as np
    from ase.build.rotate import rotation_matrix_from_points
    from ase.data import atomic_numbers

    def array(values, shape):
        a = np.asarray(values)
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("invalid_mode_data")
        return a.astype(float)

    left, right = spec["left"], spec["right"]
    elements, mapping = left["elements"], spec["atom_map"]
    if not isinstance(elements, list) or not isinstance(right["elements"], list):
        raise ValueError("element_lists_required")
    n = len(elements)
    if (not 2 <= n <= 256 or len(right["elements"]) != n
            or any(type(i) is not int for i in mapping) or sorted(mapping) != list(range(n))
            or any(not atomic_numbers.get(s) or right["elements"][mapping[i]] != s
                   for i, s in enumerate(elements))):
        raise ValueError("element_preserving_left_to_right_permutation_required")
    i, j = spec["bond"]
    if i == j or any(type(k) is not int or not 0 <= k < n for k in (i, j)):
        raise ValueError("two_distinct_left_atom_indices_required")
    xyz = array(left["positions_angstrom"], (n, 3))
    ref = xyz - xyz.mean(axis=0)
    axis = xyz[j] - xyz[i]
    length = np.linalg.norm(axis)
    if length < 1e-6:
        raise ValueError("undefined_bond_direction")
    axis /= length
    count = 3 * n - (5 if np.linalg.matrix_rank(ref, tol=1e-6) == 1 else 6)
    modes, picks, masses = [], [], []
    for data, peaks, order in ((left, left_peaks, list(range(n))), (right, right["peaks"], mapping)):
        if len(peaks) != count:
            raise ValueError("complete_vibrational_mode_set_required")
        pos = array(data["positions_angstrom"], (n, 3))[order]
        pos -= pos.mean(axis=0)
        rotation = rotation_matrix_from_points(pos.T, ref.T).T
        if np.linalg.norm(pos @ rotation - ref, axis=1).max() > 1e-3:
            raise ValueError("mapped_geometry_mismatch")
        mass = array(data["masses_u"], (n,))[order]
        if not (mass > 0).all():
            raise ValueError("positive_masses_required")
        masses.append(mass)
        freq = array([p["frequency"] for p in peaks], (count,))
        if min(freq) <= 0:
            raise ValueError("positive_raw_frequencies_required")
        q = array([p["displacement"] for p in peaks], (count, n, 3))[:, order] @ rotation
        # PySCF harmonic_analysis norm_mode is Cartesian (includes M**-1/2).
        # Normalize in the mass metric before projecting onto the bond derivative.
        norms = np.sqrt(np.einsum("mai,a,mai->m", q, mass, q))
        if not (norms > 0).all():
            raise ValueError("nonzero_cartesian_displacements_required")
        score = abs((q[:, j] - q[:, i]) @ axis) / (norms * np.sqrt(1/mass[i] + 1/mass[j]))
        k = int(score.argmax())
        runner = np.delete(score, k).max(initial=0)
        if (not np.isfinite(score).all() or score[k] < .85 or runner > .5
                or (abs(freq - freq[k]) < 1e-3).sum() != 1):
            raise ValueError("mixed_or_degenerate_stretch")
        modes.append(q[k].ravel() / np.linalg.norm(q[k]))
        picks.append(dict(index=k, frequency_cm1=float(freq[k]), projection=float(score[k]),
                          runner_up=float(runner), bond=[order[i], order[j]]))
    overlap = float(abs(modes[0] @ modes[1]))
    if not .85 <= overlap <= 1.000001:
        raise ValueError("insufficient_cartesian_mode_overlap")
    changes = [dict(left_index=k, right_index=mapping[k], element=elements[k],
                    left_u=float(masses[0][k]), right_u=float(masses[1][k]))
               for k in range(n) if abs(masses[0][k] - masses[1][k]) > 1e-5]
    if not any(change["left_index"] in (i, j) for change in changes):
        raise ValueError("no_mass_change_on_mapped_bond")
    return dict(status="candidate", left=picks[0], right=picks[1], mass_changes=changes,
                absolute_cartesian_overlap=overlap,
                delta_frequency_cm1=picks[1]["frequency_cm1"] - picks[0]["frequency_cm1"],
                screening="isolated_stretch_v1: projection and overlap >=0.85, runner-up <=0.5",
                limitation="Supplied modes only; verify model, isotope attribution and IR activity separately.")


def archived_stretch_review(left, right, options):
    """Use native mode order and isotope masses from the selected frequency section."""
    from ase.data import chemical_symbols

    def frame(doc):
        data = doc["data"]
        if doc.get("engine") != "gaussian":
            raise ValueError("gaussian_frequency_logs_required")
        if not data.get("vibdisps"):
            raise ValueError(data.get("mode_displacement_issue") or "missing_cartesian_displacements")
        if not data.get("vibration_masses_u"):
            raise ValueError("printed_frequency_masses_required")
        if not data.get("atomcoords") or not all(0 < z < len(chemical_symbols) for z in data["atomnos"]):
            raise ValueError("missing_mode_geometry")
        if len(data["vibfreqs"]) != len(data["vibdisps"]):
            raise ValueError("mode_displacement_inventory_mismatch")
        return dict(elements=[chemical_symbols[z] for z in data["atomnos"]],
                    positions_angstrom=data["atomcoords"][-1], masses_u=data["vibration_masses_u"],
                    peaks=[dict(frequency=f, displacement=d) for f, d in
                           zip(data["vibfreqs"], data["vibdisps"], strict=True)])

    binding = dict(analysis_ids=[left["analysis_id"], right["analysis_id"]],
                   atom_map=options.get("atom_map"), bond=options.get("bond"))
    try:
        a, b = frame(left), frame(right)
        review = stretch_review(a["peaks"], dict(left=a, right=b, bond=options["bond"], atom_map=options["atom_map"]))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        reason = f"missing_field:{exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
        return dict(**binding, status="unassigned", reason=reason)
    return {**binding, **review}
