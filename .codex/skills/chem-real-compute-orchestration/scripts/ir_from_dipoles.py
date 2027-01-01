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
    check(dipoles["inputs"] == {p: spec["sha256"][p] for p in (log, matrix)}, "unlinked dipoles")
    model = {k: record[k] for k in ("method", "basis", "charge", "spin")}
    check(model == spec["model"] and record["converged"] is True, "model or convergence mismatch")
    n = len(record["initial"]["atom"])
    masses = array(record["masses"], (n,))
    check(n >= 2 and (masses > 0).all(), "positive masses required")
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
    rows = sorted(dipoles["rows"], key=lambda row: row["mode_1based"])
    check(len(rows) == len(freq), "incomplete dipole series")
    lines = []
    for i, row in enumerate(rows):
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
    top = max(line["km_mol"] for line in lines)
    peaks = [
        dict(frequency=line["frequency"], intensity=line["km_mol"] / (top or 1)) for line in lines
    ]
    return dict(model=model, sha256=spec["sha256"], lines=lines, peaks=peaks)


if __name__ == "__main__":
    print(json.dumps(replay(json.loads(sys.argv[1])), allow_nan=False))
