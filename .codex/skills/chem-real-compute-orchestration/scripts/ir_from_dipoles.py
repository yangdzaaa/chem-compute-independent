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


def replay(spec):
    def read(name):
        path = Path(name)
        check(
            name == path.name and not path.is_symlink() and path.is_file(), "use local data files"
        )
        data = path.read_bytes()
        check(hashlib.sha256(data).hexdigest() == spec["sha256"][name], "source digest mismatch")
        return data

    log, matrix = spec["log"], spec["hessian"]
    record = json.loads(read(log).splitlines()[-1])
    dipoles = json.loads(read(spec["dipoles"]))
    selected = "directions" in spec
    source = spec["directions"] if selected else matrix
    check(dipoles["inputs"] == {p: spec["sha256"][p] for p in (log, source)}, "unlinked dipoles")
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
    if selected:
        # A selected-mode receipt pins the directions file, not the Hessian.
        # Link both through the actual vector and the recomputed frequencies.
        directions = array(np.load(io.BytesIO(read(source)), allow_pickle=False), (len(freq), n, 3))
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
        width = float(array(spec.get("fwhm"), ()))
        check(width > 0, "positive common FWHM in cm^-1 required")
        # spectroscopy_broaden_ir takes Gaussian heights, not integrated areas.
        area = width * np.sqrt(np.pi / (4 * np.log(2)))
        peaks = [dict(frequency=r["frequency"], intensity=float(r["km_mol"] / area)) for r in lines]
        return dict(
            model=model, sha256=spec["sha256"], lines=lines, total_modes=len(freq),
            scope="selected_mode_only" if selected else "all_harmonic_modes",
            normalized=False, population_weighted=False, area_unit="km/mol",
            broaden_arguments=dict(peaks=peaks, fwhm=width),
        )
    top = max(line["km_mol"] for line in lines)
    peaks = [
        dict(frequency=line["frequency"], intensity=line["km_mol"] / (top or 1)) for line in lines
    ]
    return dict(model=model, sha256=spec["sha256"], lines=lines, peaks=peaks)


if __name__ == "__main__":
    print(json.dumps(replay(json.loads(sys.argv[1])), allow_nan=False))
