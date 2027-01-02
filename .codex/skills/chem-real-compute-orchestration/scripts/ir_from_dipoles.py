"""Replay archived PySCF modes and paired dipoles; no electronic structure calls."""

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from pyscf.data.nist import BOHR
from pyscf.hessian.thermo import harmonic_analysis


def check(test, reason):
    if not test:
        raise ValueError(reason)


def array(value, shape):
    data = np.asarray(value)
    check(
        data.shape == shape and data.dtype.kind in "if" and np.isfinite(data).all(),
        f"finite numeric data of shape {shape} required",
    )
    return data.astype(float)


def strength(sample):
    step = float(array(sample["step_bohr_sqrt_u"], ()))
    check(step > 0, "positive normal coordinate step required")
    derivative = (array(sample["plus_D"], (3,)) - array(sample["minus_D"], (3,))) / (
        2 * step * BOHR
    )
    # ASE Infrared convention: (D/Angstrom)^2/u -> km/mol.
    intensity = float(42.255 * (derivative @ derivative))
    check(np.isfinite(intensity), "nonfinite intensity")
    return step, intensity


def select_mode(request, coords, masses, freq, modes, log_sha256):
    """A reviewed fingerprint mode need not be assignable to an isolated bond."""
    if "mode" in request:
        check("bond" not in request, "choose a mode or bond, not both")
        selected = request["mode"]
        index = selected["mode_1based"]
        check(selected["log_sha256"] == log_sha256, "selected mode geometry source mismatch")
        check(type(index) is int and 1 <= index <= len(freq), "invalid selected mode")
        k = index - 1
        check(abs(float(array(selected["wavenumber_cm1"], ())) - freq[k]) < 1e-4
              and (abs(freq - freq[k]) < .001).sum() == 1,
              "check raw wavenumber, mode order or degeneracy")
        return k, {}, dict(selection="reviewed_vibration", bond_assigned=False)
    i, j = request["bond"]
    check(i != j and all(type(k) is int and 0 <= k < len(masses) for k in (i, j)), "check bond indices")
    axis = coords[j] - coords[i]
    check(np.linalg.norm(axis) > 1e-6, "undefined bond direction")
    # Same isolated-stretch screen as molecular_stretch; norm_mode is already mass normalized.
    projection = abs((modes[:, j] - modes[:, i]) @ (axis / np.linalg.norm(axis))) / np.sqrt(
        1/masses[i] + 1/masses[j])
    k = int(projection.argmax())
    runner = np.delete(projection, k).max(initial=0)
    check(projection[k] >= .85 and runner <= .5 and (abs(freq - freq[k]) < .001).sum() == 1,
          "mixed_or_degenerate_stretch")
    return k, dict(bond=[i, j]), dict(projection=float(projection[k]), runner_up=float(runner))


def plan_dipoles(request, state, coords, masses, freq, modes, directions, dipoles, inputs, log):
    """Only preview signed dipole tasks, in the original Cartesian frame."""
    k, bond, evidence = select_mode(request, coords, masses, freq, modes, inputs[log])
    q = directions[k]
    check(min(np.linalg.norm(modes[k] - q), np.linalg.norm(modes[k] + q)) < 1e-6,
          "archived direction mismatch")
    steps = sorted(array(request["steps_bohr_sqrt_u"], (2,)))
    check(0 < steps[0] < steps[1], "review two distinct positive steps")
    samples = {}
    if dipoles is not None:
        check(dipoles["mode_1based"] == k+1 and abs(dipoles["wavenumber_cm1"] - freq[k]) < 1e-4
              and np.allclose(q, array(dipoles["q"], q.shape), atol=1e-8, rtol=0),
              "dipole mode mismatch")
        for row in dipoles["values"]:
            step = float(array(row["step_bohr_sqrt_u"], ()))
            check(step > 0 and step not in samples, "ambiguous step")
            samples[step] = row
    tasks, values = [], []
    for step in steps:
        entry = dict(step_bohr_sqrt_u=float(step))
        for sign, key in ((1, "plus_D"), (-1, "minus_D")):
            existing = samples.get(step, {}).get(key)
            entry[key] = None if existing is None else array(existing, (3,)).tolist()
            if existing is None:
                xyz = coords + sign*step*q
                check(np.isfinite(xyz).all(), "nonfinite displacement")
                atom = [[a[0], v.tolist()] for a, v in zip(state["atom"], xyz, strict=True)]
                tasks.append(dict(signed_step_bohr_sqrt_u=float(sign*step), field=key,
                                  geometry=dict(atom=atom, charge=state["charge"], spin=state["spin"], unit="Bohr")))
        values.append(entry)
    return dict(executed=False, quantity="fixed_geometry_dipole_Debye", missing=tasks, **evidence,
                receipt_template=dict(inputs=inputs, mode_1based=k+1, wavenumber_cm1=float(freq[k]),
                                      q=q.tolist(), values=values, **bond))


def inventory(request, read, state, coords, masses, freq, modes, directions, inputs, log):
    """Audit one final geometry, counting signed samples rather than files."""
    names = request["inventory"]
    check(set(request) - {"window_cm1"} == {"inventory", "steps_bohr_sqrt_u"} and isinstance(names, list),
          "give only the receipt inventory and two target steps")
    receipts = {}
    for name in names:
        row = json.loads(read(name))
        check(row["inputs"] == inputs, "unlinked dipoles")
        i = row["mode_1based"]
        check(type(i) is int and 1 <= i <= len(freq) and i not in receipts,
              "one reviewed receipt per mode required")
        receipts[i] = (name, row)
    rows = []
    window = request.get("window_cm1")
    if "window_cm1" in request:
        lo, hi = array(window, (2,))
        check(0 < lo < hi, "ascending positive raw wavenumber window required")
        candidates = [
            dict(mode_1based=i, wavenumber_cm1=float(v), log_sha256=inputs[log])
            for i, v in enumerate(freq, 1) if lo <= v <= hi
        ]
        info = dict(scope="raw_wavenumber_window", window_cm1=window, candidates=candidates,
                    intensities_verified=False)
        if len(candidates) != 1:
            return dict(**info, executed=False, missing_single_points=None,
                        reason="review_multiple_modes" if candidates else "no_mode_in_window")
        mode, = candidates
        name, row = receipts.get(mode["mode_1based"], (None, None))
        plan = plan_dipoles(dict(mode=mode, steps_bohr_sqrt_u=request["steps_bohr_sqrt_u"]),
                            state, coords, masses, freq, modes, directions, row, inputs, log)
        return dict(**info, **plan, dipoles=name, missing_single_points=len(plan["missing"]))
    for i, v in enumerate(freq, 1):
        name, row = receipts.get(i, (None, None))
        mode = dict(mode_1based=i, wavenumber_cm1=float(v), log_sha256=inputs[log])
        plan = plan_dipoles(dict(mode=mode, steps_bohr_sqrt_u=request["steps_bohr_sqrt_u"]),
                            state, coords, masses, freq, modes, directions, row, inputs, log)
        missing = [task["signed_step_bohr_sqrt_u"] for task in plan["missing"]]
        rows.append(dict(mode=mode, dipoles=name, missing_signed_steps_bohr_sqrt_u=missing))
    return dict(executed=False, scope="fixed_geometry_dipole_inventory_only", intensities_verified=False,
                steps_bohr_sqrt_u=request["steps_bohr_sqrt_u"], modes=rows,
                missing_single_points=sum(len(r["missing_signed_steps_bohr_sqrt_u"]) for r in rows))


def isotope_stretch(request, geometry, h, state, masses, original, directions):
    """Same Cartesian Hessian; independently remove rigid motions at each mass."""
    check(set(request) == {"bond", "atom_index", "target_mass_u", "unconstrained"}
          and request["unconstrained"] is True, "unconstrained single-site isotope request required")
    index = request["atom_index"]
    mass = float(array(request["target_mass_u"], ()))
    check(type(index) is int and 0 <= index < len(masses) and index in request["bond"]
          and mass > 0 and abs(mass - masses[index]) > 1e-5, "change one mass on the selected bond")
    target = masses.copy()
    target[index] = mass
    changed = harmonic_analysis(geometry, h, mass=target, exclude_trans=True, exclude_rot=True,
                                imaginary_freq=False)
    picks, vectors = [], []
    for data, weights in ((original, masses), (changed, target)):
        freq, modes = data["freq_wavenumber"], data["norm_mode"]
        check(len(freq) == len(directions) and np.isfinite(freq).all() and np.all(freq > 0),
              "check isotope rigid modes or nonpositive frequencies")
        k, _, score = select_mode(request, geometry.atom_coords(), weights, freq, modes, None)
        if data is original:
            check(min(np.linalg.norm(directions[k] - modes[k]), np.linalg.norm(directions[k] + modes[k])) < 1e-6,
                  "archived direction mismatch")
        # Conservative numerical isolation screen, not experimental resolution.
        gaps = np.delete(abs(freq - freq[k]), k)
        check(not len(gaps) or min(gaps) > 1., "near-degenerate stretch: review mode subspace")
        picks.append(dict(mode_1based=k + 1, frequency_cm1=float(freq[k]), **score))
        vectors.append(modes[k].ravel() / np.linalg.norm(modes[k]))
    overlap = float(abs(vectors[0] @ vectors[1]))
    check(overlap >= .85, "insufficient_cartesian_mode_overlap")
    return dict(status="candidate", scope="fixed_hessian_position_only", frequency_scale=1,
                isotope_intensities_available=False, bond=request["bond"], atom_index=index,
                element=state["atom"][index][0], original_masses_u=masses.tolist(), target_masses_u=target.tolist(),
                left=picks[0], right=picks[1], absolute_cartesian_overlap=overlap,
                delta_frequency_cm1=picks[1]["frequency_cm1"] - picks[0]["frequency_cm1"])


def replay(spec):
    # Keep the standalone basename-only contract except for pinned isotope
    # inputs explicitly named under the current project. Never search by stem.
    files = None
    if "isotope_stretch" in spec:
        paths = {key: spec[key] for key in ("log", "hessian", "directions") if key in spec}
        if any(Path(name).name != name for name in paths.values()):
            from chem_compute_ops.project_application import ProjectApplication
            from chem_compute_ops.project_file_store import ProjectFileStore

            check(all(name in spec["sha256"] and not Path(name).is_absolute()
                      and ".." not in Path(name).parts and Path(name).as_posix() == name
                      and Path(name).suffix.lower() == (".json" if key == "log" else ".npy")
                      for key, name in paths.items()), "use pinned project-relative isotope inputs")
            app = ProjectApplication(Path.cwd())
            check(app.project_root == Path.cwd(), "run from the source project root")
            files = ProjectFileStore(app.project_root, app.authority_context["evidence_root"],
                                     durable_store=app.durable_store, protection_snapshot=app.protection_snapshot)

    def read(name):
        path = Path(name)
        if files is not None and name in paths.values():
            with files.open_binary(name) as stream:
                data = stream.read(4_000_001)
            check(len(data) <= 4_000_000, "isotope input exceeds project IR size limit")
        else:
            check(name == path.name and not path.is_symlink() and path.is_file(), "use local data files")
            data = path.read_bytes()
        check(hashlib.sha256(data).hexdigest() == spec["sha256"][name], "source digest mismatch")
        return data

    if "frequency_source" in spec:
        read(spec["frequency_source"]["path"])
        missing = [k for k in ("log", "hessian", "directions") if not spec.get(k)]
        if missing and "plan_dipoles" in spec:
            return dict(executed=False, scope="full_precision_mode_sources_required",
                        missing_sources=missing, missing_single_points=None, intensities_verified=False)
        check(not missing, "full precision mode sources required")
    log, matrix = spec["log"], spec["hessian"]
    record = json.loads(read(log).splitlines()[-1])
    planning = "plan_dipoles" in spec
    isotope = "isotope_stretch" in spec
    if isotope:
        check("directions" in spec and not spec.keys() - {"log", "hessian", "directions", "model", "sha256",
                                                          "frequency_source", "isotope_stretch"},
              "isotope review requires directions and excludes dipole or scaling options")
    dipoles = None if isotope or (planning and "dipoles" not in spec) else json.loads(read(spec["dipoles"]))
    selected = "directions" in spec
    source = spec["directions"] if selected else matrix
    inputs = {p: spec["sha256"][p] for p in (log, source)}
    check(not planning or selected, "directions required for dipole plan")
    if not isotope and (not planning or "dipoles" in spec):
        check(dipoles["inputs"] == inputs, "unlinked dipoles")
    state = record["final"] if selected else record
    model = dict(method=record["method"], basis=record["basis"], charge=state["charge"], spin=state["spin"])
    check(model == spec["model"] and record["converged"] is True, "model or convergence mismatch")
    n = len(record["initial"]["atom"])
    masses = array(record["masses"], (n,))
    check(n >= 2 and (masses > 0).all(), "positive masses required")
    if selected:
        initial = record["initial"]
        check(
            state["unit"] == initial["unit"] == "Angstrom"
            and all(initial[k] == state[k] for k in ("charge", "spin"))
            and [a[0] for a in initial["atom"]] == [a[0] for a in state["atom"]],
            "changed state, atom order or units",
        )
        coords = array([a[1] for a in state["atom"]], (n, 3)) / BOHR
    else:
        coords = array(record["final_A"], (n, 3)) / BOHR
    h = array(np.load(io.BytesIO(read(matrix)), allow_pickle=False), (n, n, 3, 3))
    check(np.allclose(h, h.transpose(1, 0, 3, 2), atol=1e-6), "asymmetric Hessian")

    class Geometry:
        verbose = 0

        def atom_coords(self):
            return coords

    modes = harmonic_analysis(Geometry(), h, mass=masses, imaginary_freq=False)
    freq = modes["freq_wavenumber"]
    check(
        len(freq)
        and np.all(freq > 0)
        and np.allclose(freq, array(record["frequencies_cm1"], freq.shape), atol=1e-4, rtol=0),
        "check geometry, masses, frequencies and minimum",
    )
    if "frequency_source" in spec:
        # Tie the selected calculation to the original printed geometry, not its filename.
        printed = spec["frequency_source"]
        fragment = printed["fragment"]
        check(all(state[k] == fragment[k] for k in ("charge", "spin", "unit"))
              and [a[0] for a in state["atom"]] == [a[0] for a in fragment["atom"]]
              and np.allclose(coords * BOHR, array([a[1] for a in fragment["atom"]], (n, 3)), atol=1e-10, rtol=0)
              and np.allclose(freq, array(printed["raw_cm1"], freq.shape), atol=1e-4, rtol=0),
              "frequency source geometry or mode table mismatch")
    if selected:
        # A selected-mode receipt pins the directions file, not the Hessian.
        # Link both through the actual vector and the recomputed frequencies.
        directions = array(np.load(io.BytesIO(read(source)), allow_pickle=False), (len(freq), n, 3))
        if isotope:
            result = isotope_stretch(spec["isotope_stretch"], Geometry(), h, state, masses, modes, directions)
            return dict(model=model, sha256=spec["sha256"], **result)
        if planning and "window_cm1" in spec["plan_dipoles"]:
            check("inventory" in spec["plan_dipoles"], "review receipt inventory before counting a window")
        if planning and "inventory" in spec["plan_dipoles"]:
            check(dipoles is None, "list receipts in inventory instead of dipoles")
            audit = inventory(spec["plan_dipoles"], read, state, coords, masses, freq, modes["norm_mode"],
                              directions, inputs, log)
            if audit.get("dipoles") and audit["missing_single_points"] == 0:
                # Only the unique complete window has a receipt to replay. Keep its
                # pins independent of other inventory entries and never promote a plan.
                names = [log, matrix, source, audit["dipoles"]]
                if "frequency_source" in spec:
                    names.append(spec["frequency_source"]["path"])
                audit["replay_request"] = dict(
                    log=log, hessian=matrix, directions=source, model=model, dipoles=audit["dipoles"],
                    sha256={name: spec["sha256"][name] for name in names},
                    **{k: spec[k] for k in ("frequency_source", "fwhm") if k in spec},
                )
            return dict(model=model, sha256=spec["sha256"], **audit)
        if planning:
            plan = plan_dipoles(spec["plan_dipoles"], state, coords, masses, freq, modes["norm_mode"],
                                directions, dipoles, inputs, log)
            return dict(model=model, sha256=spec["sha256"], **plan)
        index = dipoles["mode_1based"]
        check(type(index) is int and 1 <= index <= len(freq), "invalid selected mode")
        check(
            np.allclose(directions[index - 1], array(dipoles["q"], (n, 3)), atol=1e-8, rtol=0),
            "dipole direction mismatch",
        )
        rows = [(index - 1, dipoles)]
    else:
        series = sorted(dipoles["rows"], key=lambda row: row["mode_1based"])
        check(len(series) == len(freq), "incomplete dipole series")
        rows = enumerate(series)
    lines = []
    for i, row in rows:
        q = modes["norm_mode"][i]
        given = array(row["q"], q.shape)
        check(
            row["mode_1based"] == i + 1
            and abs(row["wavenumber_cm1"] - freq[i]) < 1e-4
            and min(np.linalg.norm(given - q), np.linalg.norm(given + q)) < 1e-6,
            f"mode {i + 1}: check identity, normalization or degenerate mixing",
        )
        values = sorted(strength(sample) for sample in row["values"])
        check(len(set(t for t, _ in values)) >= 2, f"mode {i + 1}: need two distinct paired steps")
        check(
            all(np.isclose(v, values[0][1], rtol=0.001, atol=1e-4) for _, v in values),
            f"mode {i + 1}: step-sensitive dipole derivative",
        )
        lines.append(dict(mode_1based=i + 1, frequency=float(row["wavenumber_cm1"]), km_mol=values[0][1]))
    if selected or "fwhm" in spec:
        result = dict(
            model=model, sha256=spec["sha256"], lines=lines, total_modes=len(freq),
            scope="selected_mode_only" if selected else "all_harmonic_modes",
            normalized=False, population_weighted=False, area_unit="km/mol",
        )
        if "fwhm" not in spec:
            return result  # Integrated intensity does not require a plotting width.
        width = float(array(spec["fwhm"], ()))
        check(width > 0, "positive common FWHM in cm^-1 required")
        # spectroscopy_broaden_ir takes Gaussian heights, not integrated areas.
        area = width * np.sqrt(np.pi / (4 * np.log(2)))
        peaks = [dict(frequency=r["frequency"], intensity=float(r["km_mol"] / area)) for r in lines]
        return dict(**result, broaden_arguments=dict(peaks=peaks, fwhm=width))
    top = max(line["km_mol"] for line in lines)
    peaks = [
        dict(frequency=line["frequency"], intensity=line["km_mol"] / (top or 1)) for line in lines
    ]
    return dict(model=model, sha256=spec["sha256"], lines=lines, peaks=peaks)


if __name__ == "__main__":
    print(json.dumps(replay(json.loads(sys.argv[1])), allow_nan=False))
