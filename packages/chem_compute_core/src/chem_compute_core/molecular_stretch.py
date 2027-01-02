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

    def isolate(data, peaks, bond):
        elements = data["elements"]
        n = len(elements)
        if not 2 <= n <= 256 or any(not atomic_numbers.get(s) for s in elements):
            raise ValueError("invalid_mode_elements")
        i, j = bond
        if i == j or any(type(k) is not int or not 0 <= k < n for k in (i, j)):
            raise ValueError("two_distinct_atom_indices_required")
        xyz = array(data["positions_angstrom"], (n, 3))
        ref = xyz - xyz.mean(axis=0)
        axis = xyz[j] - xyz[i]
        length = np.linalg.norm(axis)
        if length < 1e-6:
            raise ValueError("undefined_bond_direction")
        axis /= length
        count = 3 * n - (5 if np.linalg.matrix_rank(ref, tol=1e-6) == 1 else 6)
        if len(peaks) != count:
            raise ValueError("complete_vibrational_mode_set_required")
        mass = array(data["masses_u"], (n,))
        if not (mass > 0).all():
            raise ValueError("positive_masses_required")
        freq = array([p["frequency"] for p in peaks], (count,))
        if min(freq) <= 0:
            raise ValueError("positive_raw_frequencies_required")
        q = array([p["displacement"] for p in peaks], (count, n, 3))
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
        pick = dict(index=k, frequency_cm1=float(freq[k]), projection=float(score[k]),
                    runner_up=float(runner), bond=[i, j])
        # A small runner-up projection does not imply frequency isolation.
        # Show the nearest *other* mode in this file, never use it to pair files.
        if count > 1:
            gaps = abs(freq - freq[k])
            gaps[k] = np.inf
            gap = float(gaps.min())
            pick["nearest_gap_cm1"] = gap
            pick["nearest_mode_indices"] = np.flatnonzero(np.isclose(gaps, gap, rtol=0, atol=1e-9)).tolist()
        return pick, ref, mass, q[k] / np.linalg.norm(q[k])

    isolation = ("Inspect raw within-file gaps against numerical uncertainty. Near degeneracy, "
                 "compare the mode subspace, not individual indices.")
    left, right = spec["left"], spec["right"]
    elements = left["elements"]
    if not isinstance(elements, list) or not isinstance(right["elements"], list):
        raise ValueError("element_lists_required")
    if spec.get("comparison_kind") == "local_bond":
        if spec.get("atom_map") is not None:
            raise ValueError("use_two_local_bonds_not_whole_molecule_map")
        picks = []
        for data, peaks, key in ((left, left_peaks, "bond"), (right, right["peaks"], "right_bond")):
            pick, _, mass, _ = isolate(data, peaks, spec[key])
            pick.update(elements=[data["elements"][i] for i in pick["bond"]],
                        masses_u=mass[pick["bond"]].tolist())
            picks.append(pick)
        if picks[0]["elements"] != picks[1]["elements"]:
            raise ValueError("ordered_bond_elements_must_correspond")
        return dict(status="candidate", isolation_review=isolation, comparison_kind="local_bond", left=picks[0], right=picks[1],
                    screening="Independent Cartesian bond derivatives in mass metric: projection >=0.85, runner-up <=0.5",
                    limitation="Verify both bonds, models and masses. Local character only; not identical modes, "
                               "a causal frequency shift or evidence of IR activity.")

    mapping = spec["atom_map"]
    n = len(elements)
    if (not 2 <= n <= 256 or len(right["elements"]) != n
            or any(type(i) is not int for i in mapping) or sorted(mapping) != list(range(n))
            or any(not atomic_numbers.get(s) or right["elements"][mapping[i]] != s
                   for i, s in enumerate(elements))):
        raise ValueError("element_preserving_left_to_right_permutation_required")
    i, j = spec["bond"]
    first, ref, ma, qa = isolate(left, left_peaks, [i, j])
    second, pos, mb, qb = isolate(right, right["peaks"], [mapping[i], mapping[j]])
    rotation = rotation_matrix_from_points(pos[mapping].T, ref.T).T
    if np.linalg.norm(pos[mapping] @ rotation - ref, axis=1).max() > 1e-3:
        raise ValueError("mapped_geometry_mismatch")
    picks, masses = [first, second], [ma, mb[mapping]]
    modes = [qa.ravel(), (qb[mapping] @ rotation).ravel()]
    overlap = float(abs(modes[0] @ modes[1]))
    if not .85 <= overlap <= 1.000001:
        raise ValueError("insufficient_cartesian_mode_overlap")
    changes = [dict(left_index=k, right_index=mapping[k], element=elements[k],
                    left_u=float(masses[0][k]), right_u=float(masses[1][k]))
               for k in range(n) if abs(masses[0][k] - masses[1][k]) > 1e-5]
    kind = spec.get("comparison_kind", "isotope")
    if kind not in ("mode", "isotope"):
        raise ValueError("unknown_stretch_comparison_kind")
    if kind == "isotope" and not any(change["left_index"] in (i, j) for change in changes):
        raise ValueError("no_mass_change_on_mapped_bond")
    return dict(status="candidate", isolation_review=isolation, comparison_kind=kind, left=picks[0], right=picks[1], mass_changes=changes,
                absolute_cartesian_overlap=overlap,
                delta_frequency_cm1=picks[1]["frequency_cm1"] - picks[0]["frequency_cm1"],
                screening="isolated_stretch_v1: projection and overlap >=0.85, runner-up <=0.5",
                limitation="Supplied modes only; verify model, isotope attribution and IR activity separately.")


def _orca_frame(doc, *, reweight=None):
    """ORCA HESS full Cartesian modes, or a checked mass change at fixed force constants."""
    import numpy as np
    from ase import Atoms, units
    from ase.vibrations.data import VibrationsData

    d = doc["data"]
    if doc["source"].get("format") != "hess":
        raise ValueError("orca_hess_required")
    x = np.asarray(d["atomcoords"][-1])
    n = len(x)
    if not 3 <= n <= 100 or np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-6) < 2:
        raise ValueError("small_nonlinear_molecule_required")
    masses = np.asarray(d["atommasses"])
    atoms = Atoms(numbers=d["atomnos"], positions=x, masses=masses)
    f = np.asarray(d["vibfreqs"])
    if (d.get("mode_indices") != list(range(3*n)) or f.shape != (3*n,)
            or np.any(f[:6] != 0) or np.any(f[6:] <= 0)):
        raise ValueError("six_rigid_zeros_and_positive_vibrations_required")

    def as_frame(freqs, modes, mass):
        return dict(elements=atoms.get_chemical_symbols(), positions_angstrom=x.tolist(),
                    masses_u=mass.tolist(), peaks=[dict(frequency=float(v), displacement=q.tolist())
                    for v, q in zip(freqs[6:], modes[6:], strict=True)])

    if reweight is None:
        modes = np.asarray(d.get("vibdisps"))
        if d.get("displacement_convention") != "cartesian" or modes.shape != (3*n, n, 3):
            raise ValueError("orca_cartesian_modes_required")
        weighted = (modes[6:] * np.sqrt(masses[:, None])).reshape(3*n-6, -1)
        norms = np.linalg.norm(weighted, axis=1)
        if not np.all(norms > 0):
            raise ValueError("missing_cartesian_modes")
        weighted /= norms[:, None]
        if not np.allclose(weighted @ weighted.T, np.eye(len(norms)), atol=1e-4):
            raise ValueError("nonorthogonal_mass_metric")
        return as_frame(f, modes, masses)

    if reweight.get("unconstrained") is not True:
        raise ValueError("confirm_unconstrained_frequency_analysis")
    if "hessian_hartree_bohr2" not in d:
        raise ValueError(d.get("hessian_issue", "full_cartesian_hessian_required"))
    values = reweight["target_masses_u"]
    if not isinstance(values, list) or any(type(v) not in (int, float) for v in values):
        raise ValueError("complete_positive_target_masses_required")
    new = np.asarray(values, dtype=float)
    if new.shape != (n,) or not np.isfinite(new).all() or np.any(new <= 0):
        raise ValueError("complete_positive_target_masses_required")
    h = np.asarray(d["hessian_hartree_bohr2"]) * (units.Hartree / units.Bohr**2)
    source = VibrationsData.from_2d(atoms, (h + h.T) / 2)
    target = source.with_new_masses(new)
    before, after = source.get_frequencies(), target.get_frequencies()
    for values in (before, after):
        if (not np.isfinite(values).all() or max(abs(values[:6])) > 2
                or np.any(values[6:].imag) or min(values[6:].real) <= 2):
            raise ValueError("hessian_rigid_or_imaginary_modes_unresolved")
    error = max(abs(before.real[6:] - f[6:]))
    if error > 0.5:
        raise ValueError("hessian_printed_frequency_mismatch")
    return (as_frame(f, source.get_modes(), masses), as_frame(after.real, target.get_modes(), new),
            dict(method="fixed_cartesian_hessian_mass_reweighting", max_frequency_error_cm1=float(error),
                 source_matrix_unit="hartree/bohr^2", isotope_intensities_available=False,
                 right_index_basis="recomputed_3N_ascending"))


def archived_stretch_review(left, right, options):
    """Use native mode order and isotope masses from the selected frequency section."""
    from ase.data import chemical_symbols

    def frame(doc):
        if doc.get("engine") == "orca":
            return _orca_frame(doc)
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

    binding = dict(analysis_ids=[doc["analysis_id"] for doc in (left, right) if doc is not None],
                   atom_map=options.get("atom_map"), bond=options.get("bond"))
    try:
        if right is None:
            if left.get("engine") != "orca" or "atom_map" in options:
                raise ValueError("single_orca_hess_in_native_order_required")
            a, b, evidence = _orca_frame(left, reweight=options)
            binding.update(evidence, atom_map=list(range(len(a["elements"]))))
        else:
            a, b = frame(left), frame(right)
        kind = options.get("comparison_kind", "isotope")
        if right is None and kind != "isotope":
            raise ValueError("mode_comparison_requires_two_documents")
        spec = dict(left=a, right=b, bond=options["bond"], atom_map=binding["atom_map"], comparison_kind=kind)
        if kind == "local_bond":
            spec["right_bond"] = options["right_bond"]
        review = stretch_review(a["peaks"], spec)
        for side, doc in (("left", left), ("right", right if right is not None else left)):
            if doc.get("engine") == "orca":
                review[side]["index"] += 6  # Only ORCA preserves the six rigid columns.
                if "nearest_mode_indices" in review[side]:
                    review[side]["nearest_mode_indices"] = [i + 6 for i in review[side]["nearest_mode_indices"]]
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        reason = f"missing_field:{exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
        return dict(**binding, status="unassigned", reason=reason)
    return {**binding, **review}
