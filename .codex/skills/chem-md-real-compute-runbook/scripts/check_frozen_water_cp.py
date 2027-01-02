"""Read one verified md_frozen_pair and two PySCF ghost receipts; never execute archived code."""

import argparse
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from ase.units import Hartree, kJ, mol


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def field(text, pattern):
    matches = re.findall(pattern, text, re.M)
    require(len(matches) == 1, f"missing or ambiguous log field: {pattern}")
    return matches[0].strip()


def read_file(path):
    """Only explicit local files. No archive-supplied paths, symlinks or traversal."""
    path = Path(path)
    require(".." not in path.parts and path.name, "explicit file without traversal required")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    parent = os.open(path.anchor or ".", flags | os.O_DIRECTORY)
    try:
        for part in path.parts[bool(path.anchor):-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = child
        require(stat.S_ISREG(os.stat(path.name, dir_fd=parent, follow_symlinks=False).st_mode),
                "regular file required")
        with os.fdopen(os.open(path.name, flags | os.O_NONBLOCK, dir_fd=parent), "rb") as f:
            require(stat.S_ISREG(os.fstat(f.fileno()).st_mode), "regular file required")
            data = f.read(8_388_609)
            require(len(data) <= 8_388_608, "small receipts/logs only")
            return data
    finally:
        os.close(parent)


def printed_atoms(text, tagged):
    electrons = 10 if len(tagged) == 3 or any(s.startswith("ghost-") for s, _ in tagged) else 20
    for key, value in [(r"num\. electrons", str(electrons)), ("charge", "0"), (r"spin .*2S\)", "0"),
                       (r"Mole\.unit", "Angstrom"), (r"num\. atoms", str(len(tagged)))]:
        require(field(text, rf"^\[INPUT\] {key} = (.+)$") == value, f"check printed {key}")
    lines = re.findall(r"^\[INPUT\]\s+(\d+)\s+(\S+)\s+(.+?)\s+AA\b", text, re.M)
    for j, ((idx, sym, xyz), (s, pos)) in enumerate(zip(lines, tagged, strict=True), 1):
        require(len(pos) == 3 and int(idx) == j and sym.lower() == s.lower()
                and all(abs(float(x)-y) <= 1e-9 for x, y in zip(xyz.split(), pos, strict=True)),
                "printed real/ghost centers differ from dimer")


def ghost(files, role, raw_hash, components, atoms, model, logs):
    # Only follow caller-named files, not paths, code or commands inside receipts.
    require(files and len(files) == 3, "missing ghost files: " + role)
    args = json.loads(read_file(files[0]))["args"][0]
    request = json.loads(args)
    receipt = json.loads(read_file(files[1]))
    result = receipt["result"]
    data = read_file(files[2])
    text = data.decode()
    obs = json.loads(result["stdout"])
    require(result["status"] == "completed" and digest(result["stdout"].encode()) == result["stdout_sha256"]
            and receipt["canonical_tool"] == "local_run_python_env" and receipt["status"] == "ok"
            and result["exit_code"] == 0 and obs["converged"] is True
            and obs["input_sha256"] == digest(args.encode()) and obs["sha256"] == digest(data),
            "check ghost execution, input and log digests")
    ab = components["dimer"]
    ids = ab["particle_ids"]
    real = components[role]["particle_ids"]
    require(request["read_sha256"] == raw_hash and request["role"] == role
            and all(request[k] == ab[k] for k in ("source", "particle_ids", "step", "time_ps"))
            and request["real_ids"] == real and request["ghost_ids"] == [i for i in ids if i not in real],
            "different source receipt, frame or monomer")
    tagged = [[s if i in real else "ghost-" + s, xyz] for i, (s, xyz) in atoms.items()]
    charges = [{"O": 8, "H": 1}.get(s, 0) for s, _ in tagged]
    require(request["geometry"] == dict(atom=tagged, charge=0, spin=0, unit="Angstrom")
            and request["charges"] == obs["atom_charges"] == charges
            and obs["nelectron"] == 10 and obs["spin"] == 0,
            "check ghost identities, positions, nuclear charges and electrons")
    require(request["model"] == model and field(text, r"^method = (.+)$") == model["method"]
            and field(text, r"^basis = (.+)$") == model["basis"]
            and field(text, r"^XC functionals = (.+)$") == model["xc"], "different printed model")
    printed_atoms(text, tagged)
    ao = obs["ao_per_site"]
    require(len(ao) == 6 and all(type(v) is int and v > 0 for v in ao)
            and sum(ao) == int(field(text, r"^number of NR cGTOs = (\d+)$")), "check basis functions")
    require(sum(ao) == int(field(logs["dimer"], r"^number of NR cGTOs = (\d+)$"))
            and sum(v for i, v in zip(ids, ao, strict=True) if i in real)
            == int(field(logs[role], r"^number of NR cGTOs = (\d+)$")),
            "real/ghost basis size does not match original calculations")
    for tag in ("grids dens level", "nuclear repulsion", "SCF conv_tol"):
        pattern = rf"^{tag}(?: = |: )(.+)$"
        require(field(text, pattern) == field(logs[role], pattern), "check " + tag)
    energy = float(field(text, r"^converged SCF energy = (.+)$"))
    require(math.isfinite(energy) and abs(energy - obs["energy_ha"]) < 1e-9,
            "check converged energy against receipt")
    return dict(log_sha256=obs["sha256"], energy_ha=energy, ao_per_site=ao,
                grid_level=field(text, r"^grids dens level: (\d+)$"))


def check(path, raw_logs, center=None, water=None, summary=None):
    raw = read_file(path)
    data = json.loads(raw)
    report = data["md_frozen_pair"]
    require(data["status"] == "ok" and report["status"] == "observed", "first re-read all three original calculations")
    rows = report["components"]
    ab = rows["dimer"]
    model = ab["observation"]["printed_model"]
    ids = ab["particle_ids"]
    atoms = {}
    energies = {}
    logs = {}
    details = {}
    for role, file in zip(("dimer", "center", "water"), raw_logs, strict=True):
        row = rows[role]
        task = data["details"][row["task_id"]]
        require(task["status"] == "ok" and task["gate_status"] == "PASS", "unverified original task")
        detail, = task["required_followups"]
        details[role] = detail
        fragment = detail["fragments"]["pyscf"]
        obs = row["observation"]
        require(all(row[k] == ab[k] == detail[k] for k in ("source", "step", "time_ps", "joined_frame"))
                and row["particle_ids"] == detail["particle_ids"] and obs == detail["observations"]["pyscf"]
                and obs["printed_model"] == model and model["method"] == "RKS"
                and obs["printed_input_check"] == "matched" and obs["source_unit"] == "Ha"
                and row["fragment_sha256"] == digest(json.dumps(fragment, sort_keys=True).encode())
                and fragment["unit"] == "Angstrom" and not any(detail["pbc"])
                and fragment["charge"] == fragment["spin"] == row["charge"] == row["spin"] == 0,
                "check original frame, model, printed input and state")
        pin = detail["output_files"]["pyscf"]
        original = read_file(file)
        logs[role] = original.decode()
        require(digest(original) == pin["sha256"] == obs["sha256"] and pin["exit_code"] == 0
                and detail["fragment_sha256"]["pyscf"] == pin["fragment_sha256"] == row["fragment_sha256"]
                and detail["selection"] == "exact_frame_time_ps"
                and abs(float(field(logs[role], r"^converged SCF energy = (.+)$")) - obs["source_value"]) < 1e-9
                and field(logs[role], r"^method = (.+)$") == model["method"]
                and field(logs[role], r"^basis = (.+)$") == model["basis"]
                and field(logs[role], r"^XC functionals = (.+)$") == model["xc"], "original log mismatch")
        printed_atoms(logs[role], fragment["atom"])
        require(detail["input_frame_count"] == 1 and detail["pbc"] == [False]*3
                and row["charge"] == detail["charge"] and row["spin"] == detail["spin"],
                "expected isolated single frame")
        group = dict(zip(row["particle_ids"], fragment["atom"], strict=True))
        if role == "dimer":
            atoms = group
        else:
            require(sorted(s for s, _ in group.values()) == ["H", "H", "O"]
                    and all(atoms[i] == v for i, v in group.items()), "not a frozen water")
        energies[role] = obs["source_value"]
    require(len(set(logs.values())) == 3 and len(atoms) == len(ids) == 6 and sorted(ids) == sorted(
        rows["center"]["particle_ids"] + rows["water"]["particle_ids"]), "water partition")
    require(details["dimer"]["center"] == details["center"]["center"]
            and sorted(details["dimer"]["neighbors"]) == sorted(rows["water"]["particle_ids"])
            and all(details[role]["center"] in rows[role]["particle_ids"]
                    and atoms[details[role]["center"]][0] == "O" for role in ("center", "water")),
            "center/partner oxygen mismatch")
    for tag in ("grids dens level", "SCF conv_tol"):
        require(len({field(text, rf"^{tag}(?: = |: )(.+)$") for text in logs.values()}) == 1,
                "check original " + tag)
    factor = Hartree * mol / kJ
    uncorrected = (energies["dimer"] - energies["center"] - energies["water"]) * factor
    require(abs(uncorrected - report["interaction_ha"] * factor) < 1e-7
            and abs(uncorrected - report["interaction_kj_mol"]) < 1e-7, "raw energy mismatch")
    result = dict(source=ab["source"], step=ab["step"], time_ps=ab["time_ps"], model=model,
                  center_ids=rows["center"]["particle_ids"], water_ids=rows["water"]["particle_ids"],
                  original_receipt_sha256=digest(raw), raw_kj_mol=uncorrected, cp_status="unavailable")
    try:
        a, b = (ghost(p, role, digest(raw), rows, atoms, model, logs)
                for p, role in ((center, "center"), (water, "water")))
        require(a["log_sha256"] != b["log_sha256"] and a["ao_per_site"] == b["ao_per_site"]
                and a["grid_level"] == b["grid_level"], "check distinct logs, basis and grid")
        cp = (energies["dimer"] - a["energy_ha"] - b["energy_ha"]) * factor
        result.update(cp_status="observed", counterpoise_kj_mol=cp, correction_kj_mol=cp-uncorrected,
                      center=a, water=b)
    except (KeyError, OSError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        return dict(result, reason=str(exc))
    if summary:
        try:
            entry, = [r for r in json.loads(read_file(summary))["rows"]
                      if r["original_receipt_sha256"] == digest(raw)]
            require(entry["step"] == ab["step"] and entry["ghost_logs"] == dict(
                center=a["log_sha256"], water=b["log_sha256"])
                and abs(entry["dimer_ha"]-energies["dimer"]) < 1e-9
                and abs(entry["ghost_states_ha"]["center"]-a["energy_ha"]) < 1e-9
                and abs(entry["ghost_states_ha"]["water"]-b["energy_ha"]) < 1e-9
                and all(abs(entry[k]-result[k]) < 1e-7 for k in
                        ("raw_kj_mol", "counterpoise_kj_mol", "correction_kj_mol")), "summary conflict")
            result["summary"] = "matched"
        except (KeyError, OSError, TypeError, ValueError, IndexError, AttributeError, OverflowError):
            result["summary"] = "missing_or_conflicting_do_not_use_summary"
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--original", required=True, nargs=3, metavar=("AB_LOG", "A_LOG", "B_LOG"))
    for role in ("center", "water"):
        cli.add_argument("--" + role, nargs=3, metavar=("ARGS", "RECEIPT", "LOG"))
    cli.add_argument("--summary", type=Path)
    opts = cli.parse_args()
    try:
        output = check(opts.receipt, opts.original, opts.center, opts.water, opts.summary)
    except (KeyError, OSError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        cli.error(f"unverified original evidence: {exc}")
    print(json.dumps(output, allow_nan=False, indent=2))
