"""Read one pinned final-geometry PySCF RHF calculation, not arbitrary script summaries."""

import hashlib
import math
import re

from ase.data import atomic_numbers
from scipy.constants import Avogadro, Planck, atm, c, physical_constants

from .external_observation import _parse, fragment_hash

_EH = physical_constants["Hartree energy"][0]
_JMOL = _EH * Avogadro


def _numbers(line, prefix, count):
    if not line.startswith(prefix):
        raise ValueError("pyscf_expected_" + prefix.split()[0].lower())
    values = [float(x) for x in line[len(prefix):].split()]
    if len(values) != count or not all(math.isfinite(x) for x in values):
        raise ValueError("pyscf_incomplete_or_nonfinite_table")
    return values


def _matrix(lines, symbols, columns):
    peak = 0.0
    for i, symbol in enumerate(symbols):
        fields = next(lines).split()
        if fields[:2] != [str(i), symbol]:
            raise ValueError("pyscf_gradient_or_mode_atom_mismatch")
        values = _numbers(" ".join(fields[2:]), "", columns)
        peak = max(peak, max(map(abs, values)))
    return peak


def _mode_table(line, lines, symbols):
    frequencies = []
    while line.startswith("Mode "):
        ids = line.split()[1:]
        if not 1 <= len(ids) <= 3 or ids != [str(len(frequencies)+i) for i in range(len(ids))]:
            raise ValueError("pyscf_mode_sequence_invalid")
        if next(lines) != "Irrep":
            raise ValueError("pyscf_incomplete_mode_table")
        freq = next(lines)
        if freq.startswith("Freq [cm^-1]") and re.search(r"\d[ij](?:\s|$)", freq):
            raise ValueError("pyscf_imaginary_mode_not_minimum")
        frequencies.extend(_numbers(freq, "Freq [cm^-1]", len(ids)))
        if min(frequencies[-len(ids):]) < 0:
            raise ValueError("pyscf_imaginary_mode_not_minimum")
        for prefix in ("Reduced mass [au]", "Force const [Dyne/A]", "Char temp [K]"):
            _numbers(next(lines), prefix, len(ids))
        if next(lines).split() != ["Normal", "mode", *(["x", "y", "z"] * len(ids))]:
            raise ValueError("pyscf_normal_modes_required")
        if not _matrix(lines, symbols, 3 * len(ids)):
            raise ValueError("pyscf_empty_normal_modes")
        line = next(lines)
    return frequencies, line


def printed_mode_inventory(raw):
    """Positions only, not a successful run, an IR intensity or a minimum."""
    text = raw.decode().replace("\r\n", "\n")
    symbols = re.findall(r"^\[INPUT\][ \t]*[0-9]+[ \t]+([A-Za-z]+)[ \t]", text, re.M)
    if (not 2 <= len(symbols) <= 100 or re.findall(r"^\[INPUT\] num\. atoms = (.*)$", text, re.M) != [str(len(symbols))]
            or len(re.findall(r"^Mode[ \t]+0(?:[ \t]|$)", text, re.M)) != 1):
        raise ValueError("single_small_molecule_mode_table_required")
    lines = iter(text.splitlines())
    try:
        values, tail = _mode_table(next(line for line in lines if line.startswith("Mode ")), lines, symbols)
    except StopIteration as exc:
        raise ValueError("pyscf_incomplete_mode_table") from exc
    if (not tail.startswith("temperature ") or len(values) not in (3 * len(symbols) - 6, 3 * len(symbols) - 5)
            or any(line.startswith(("Mode ", "Freq [")) for line in lines)):
        raise ValueError("pyscf_incomplete_or_ambiguous_mode_table")
    return values


def _thermal(text, symbols, electronic):
    def one(pattern):
        matches = re.findall(pattern, text, re.M)
        if len(matches) != 1:
            raise ValueError("pyscf_unique_gradient_modes_and_rrho_required")
        return matches[0]

    version = one(r"^PySCF version ([\d.]+)$")
    gradient = one(r"^-+ RHF gradients -+$")
    before, after = text.split(gradient)
    if "converged SCF energy" not in before or "unit = Eh/Bohr" not in before:
        raise ValueError("pyscf_final_gradient_required")
    lines = iter(after.strip().splitlines())
    if next(lines).split() != ["x", "y", "z"]:
        raise ValueError("pyscf_gradient_columns_missing")
    peak = _matrix(lines, symbols, 3)
    if peak >= 1e-5 or set(next(lines)) != {"-"}:
        raise ValueError("pyscf_final_gradient_not_small")
    line = next((line for line in lines if line.startswith("Mode ")), None)
    if line is None:
        raise ValueError("pyscf_normal_modes_required")
    frequencies, line = _mode_table(line, lines, symbols)
    if line != one(r"^temperature \S+ \[K\]$") or next(lines) != one(r"^pressure \S+ \[Pa\]$"):
        raise ValueError("pyscf_thermal_conditions_required")
    temperature = float(line.split()[1])
    pressure = float(one(r"^pressure (\S+) \[Pa\]$"))
    symmetry = int(one(r"^Symmetry number (\d+)$"))
    zpe = float(one(r"^Zero-point energy \(ZPE\) (\S+) \[Eh\].*$"))
    scf = float(one(r"^Internal energy \[Eh\] +\S+ +(\S+)$"))
    if not (abs(scf - electronic) <= 5.01e-6 and symmetry > 0
            and abs(zpe - sum(frequencies) * 50 * Planck * c / _EH) <= 5.01e-6):
        raise ValueError("pyscf_thermal_scf_or_mode_mismatch")
    result = {}
    corrections = {}
    for name, key in (("Enthalpy", "enthalpy"), ("Gibbs free energy", "freeenergy")):
        components = one(r"^" + name + r" \[J/mol\] .+$")
        value = float(one(r"^" + name + r" \[Eh\] +(\S+)$"))
        correction = sum(_numbers(components, name + " [J/mol]", 3)) / _JMOL
        if not abs(value - electronic - correction) <= 5.01e-6:
            raise ValueError("pyscf_thermal_components_mismatch")
        result[key] = value
        corrections[key] = correction * _JMOL
    entropy = _numbers(one(r"^Entropy \[J/mol/K\] .+$"), "Entropy [J/mol/K]", 5)[0]
    # PySCF prints the component terms in J/mol with three decimals.
    if not abs(corrections["enthalpy"] - corrections["freeenergy"] - temperature * entropy) <= (
        0.005 + 0.0005 * temperature + 0.00005 * abs(entropy)
    ):
        raise ValueError("pyscf_inconsistent_thermal_totals")
    if not text.rstrip().splitlines()[-1].startswith("Gibbs free energy [Eh]"):
        raise ValueError("pyscf_ambiguous_thermal_tail")
    return dict(**result, temperature=temperature, pressure=pressure / atm, frequencies_cm1=frequencies,
                rotational_symmetry_number=symmetry), dict(
        pyscf_version=version, max_gradient_ha_bohr=peak, printed_input_check="matched",
        thermal_model="RRHO", thermal_precision_hartree=1e-5, krylov_fallback="Falling back to per-root" in text,
    )


def _recompute_rrho(data, symbols, xyz, electronic, temperature):
    """Cross-check source thermochemistry before changing only the temperature."""
    import numpy as np
    from ase import Atoms, units
    from ase.thermochemistry import IdealGasThermo

    source = data["temperature"]
    pressure = data["pressure"] * atm
    if not (math.isfinite(source) and source > 0 and pressure == atm):
        raise ValueError("pyscf_rrho_requires_positive_source_temperature_and_one_atm")
    atoms = Atoms(symbols, positions=xyz)
    linear = np.linalg.matrix_rank(atoms.positions - atoms.positions.mean(axis=0), tol=1e-5) == 1
    modes = data["frequencies_cm1"]
    if len(atoms) < 2 or len(modes) != 3 * len(atoms) - (5 if linear else 6) or min(modes) <= 0:
        raise ValueError("stationary_point_modes_invalid")
    model = IdealGasThermo(
        vib_energies=[v * units.invcm for v in modes], vib_selection="exact",
        geometry="linear" if linear else "nonlinear", atoms=atoms,
        symmetrynumber=data["rotational_symmetry_number"], spin=0,
        potentialenergy=electronic * units.Hartree,
    )

    def at(t):
        h = float(model.get_enthalpy(t, verbose=False)) / units.Hartree
        g = float(model.get_gibbs_energy(t, pressure, verbose=False)) / units.Hartree
        if not math.isfinite(g) or not math.isfinite(h):
            raise ValueError("pyscf_nonfinite_rrho")
        return g, h

    g0, h0 = at(source)
    # dump_thermo prints totals rounded to five decimals in Eh. Do not
    # propagate a mismatched mass, symmetry, geometry or mode convention.
    if max(abs(g0 - data["freeenergy"]), abs(h0 - data["enthalpy"])) > 5.1e-6:
        raise ValueError("pyscf_rrho_cannot_reproduce_source_totals")
    g, h = at(temperature)
    return dict(method="ASE.IdealGasThermo", source_temperature_k=source, temperature_k=temperature,
                pressure_atm=data["pressure"], masses_amu=atoms.get_masses().tolist(),
                source_g_hartree=g0, source_h_hartree=h0, g_hartree=g, h_hartree=h)


def _gas_rhf(text, fragment, basis):
    obs = _parse("pyscf", text, len(fragment["atom"]), pyscf_fragment=fragment)
    model = obs.get("printed_model", {})
    if (obs["printed_input_check"] != "matched" or model.get("method") != "RHF"
            or model.get("basis", "").casefold() != basis.casefold()
            or re.findall(r"^ecp = (.*)$", text, re.M) != ["{}"]
            or re.search(r"(?i)solvent|pcm|ddcosmo|quasi-rrho|xc functionals|dispersion|traceback", text)):
        raise ValueError("pyscf_printed_gas_rhf_model_required")
    return obs


def ensemble_reader(params):
    """Scope the reader to this request and its explicit, independent final geometries."""
    if (params.get("ensemble_only") is not True or params.get("environment") != "gas"
            or params.get("method") != "RHF" or len(params["species"]) != 1
            or set(params) - {"ensemble_only", "species", "temperature_k", "method", "basis", "environment",
                              "reference", "target", "reactions", "plot_ensemble", "recompute_rrho_at_temperature"}):
        raise ValueError("pyscf_gas_rhf_rrho_ensemble_only")
    recalculate = params.get("recompute_rrho_at_temperature", False)
    if type(recalculate) is not bool or (recalculate and (params["reference"], params["target"]) != ("1atm", "1atm")):
        raise ValueError("pyscf_temperature_recalculation_requires_same_one_atm_standard")
    species = next(iter(params["species"].values()))
    if (species["multiplicity"] != 1 or type(species["charge"]) is not int
            or set(species) - {"multiplicity", "charge", "atomnos", "role", "smiles", "rmsd_angstrom", "conformers"}):
        raise ValueError("pyscf_closed_shell_required")
    inputs = {}
    for conf in species["conformers"]:
        if (set(conf) - {"path", "expected_sha256", "exit_code", "pyscf_fragment", "degeneracy", "atom_map"}
                or not conf.get("expected_sha256") or type(conf.get("exit_code")) is not int
                or conf["exit_code"] != 0 or "pyscf_fragment" not in conf):
            raise ValueError("pyscf_pinned_successful_final_geometry_required")
        path, fragment = conf["path"], conf["pyscf_fragment"]
        if inputs.setdefault(path, fragment) != fragment:
            raise ValueError("pyscf_conflicting_source_geometries")

    def reader(path, raw, *, segment_index, irc_role):
        if segment_index is not None or irc_role != "stationary":
            raise ValueError("pyscf_single_thermal_record_required")
        fragment = inputs[path]
        if (not isinstance(fragment, dict) or set(fragment) != {"atom", "unit", "charge", "spin"}
                or fragment["unit"] != "Angstrom" or fragment["charge"] != species["charge"]
                or fragment["spin"] != 0 or type(fragment["spin"]) is not int):
            raise ValueError("pyscf_fragment_state_or_units_mismatch")
        symbols, xyz = zip(*fragment["atom"], strict=True)
        if not all(len(row) == 3 and all(type(v) in (float, int) and math.isfinite(v) for v in row) for row in xyz):
            raise ValueError("pyscf_numeric_geometry_required")
        text = raw.decode().replace("\r\n", "\n")
        obs = _gas_rhf(text, fragment, params["basis"])
        try:
            data, evidence = _thermal(text, symbols, obs["source_value"])
        except StopIteration as exc:
            raise ValueError("pyscf_incomplete_gradient_or_modes") from exc
        if recalculate:
            data["recomputed_rrho"] = _recompute_rrho(data, symbols, xyz, obs["source_value"], params["temperature_k"])
        return dict(**data, state=[fragment["charge"], 1], electronic=obs["source_value"],
                    frames=[([atomic_numbers[s] for s in symbols], list(xyz))],
                    route="RHF " + obs["printed_model"]["basis"],
                    segment=dict(segment_index=0, segment_sha256=hashlib.sha256(raw).hexdigest(),
                                 fragment_sha256=fragment_hash(fragment), **evidence))

    return "pyscf.rhf.rrho.v1", reader


# Data travel separately in args. The caller must authorize local-runtime, choose
# a registered environment and a fresh working directory; this module never runs it.
_DDCOSMO_SP = r"""
import hashlib, io, json, re, sys
from pyscf import gto, lib, scf, solvent
lib.num_threads(1)
fragment, model = map(json.loads, sys.argv[1:])
log = io.StringIO()
mol = gto.Mole()
mol.stdout = log
mol.build(parse_arg=False, verbose=4, basis=model["basis"], atom=fragment["atom"],
          unit=fragment["unit"], charge=fragment["charge"], spin=fragment["spin"])
mf = solvent.ddCOSMO(scf.RHF(mol))
mf.with_solvent.eps = model["epsilon"]
mf.conv_tol = 1e-10
mf.chkfile = None
energy = mf.kernel()
if not mf.converged:
    raise RuntimeError("SCF not converged")
# Exclude machine, path and environment headers from the portable observation.
text = log.getvalue()
version = re.search(r"^PySCF version [^\n]+", text, re.M).group()
data = (version + "\n" + text[text.index("[INPUT] verbose"):]).encode()
with open("ddcosmo.log", "xb") as out:
    out.write(data)
print(json.dumps(dict(expected_sha256=hashlib.sha256(data).hexdigest(), energy_hartree=energy)))
"""


def _point_observation(read, source, fragment, model, *, gas=False):
    if isinstance(source, dict) and "exit_code" not in source:
        raise ValueError("pyscf_actual_exit_code_required")
    if (set(source) != {"path", "expected_sha256", "exit_code"}
            or type(source["exit_code"]) is not int or source["exit_code"] != 0):
        raise ValueError("pyscf_single_point_failed")
    raw, digest = read(source["path"])
    if digest != source["expected_sha256"]:
        raise ValueError("pyscf_single_point_revision_mismatch")
    parse = _gas_point if gas else _ddcosmo_log
    return dict(path=source["path"], sha256=digest, **parse(raw.decode(), fragment, model))


def _gas_point(text, fragment, model):
    text = text.replace("\r\n", "\n")
    obs = _gas_rhf(text, fragment, model["basis"])
    versions = re.findall(r"^PySCF version ([\w.+-]+)$", text, re.M)
    tol = re.findall(r"^SCF conv_tol = (\S+)$", text, re.M)
    if (len(versions) != 1 or len(tol) != 1 or not 0 < float(tol[0]) < math.inf
            or re.search(r"(?im)^eps = |^frozen = |^.*(?:MP2|CCSD) energy", text)):
        raise ValueError("pyscf_gas_point_settings_unconfirmed")
    return dict(version=versions[0], scf_conv_tol=float(tol[0]),
                energy_hartree=obs["source_value"], printed_input_check="matched")


def _ddcosmo_log(text, fragment, model):
    text = text.replace("\r\n", "\n")
    parsed = _parse("pyscf", text, len(fragment["atom"]), pyscf_fragment=fragment)
    if (parsed.get("printed_input_check") != "matched"
            or parsed.get("printed_model") != {"method": "ddCOSMORHF", "basis": model["basis"]}):
        raise ValueError("pyscf_single_point_input_or_model_mismatch")
    before, _, after = text.partition("converged SCF energy")
    fields = {"basis": model["basis"], "ecp": "{}", "method": "ddCOSMORHF", "SCF conv_tol": "1e-10",
              "eps": str(model["epsilon"]), "frozen": "False", "equilibrium_solvation": "False",
              "lebedev_order": "17 (110 grids per sphere)", "lmax": "6", "eta": "0.1"}
    versions = re.findall(r"^PySCF version ([\w.+-]+)$", before, re.M)
    if (len(versions) != 1 or not re.fullmatch(r" = \S+\s*", after)
            or "ddCOSMO E_diel =" not in before or re.search(r"Traceback|XC functionals|dispersion", before, re.I)
            or re.findall(r"^grids dens level: (.*)$", before, re.M) != ["3"]
            or any(re.findall("^" + re.escape(key) + r" = (.*)$", before, re.M) != [value]
                   for key, value in fields.items())):
        raise ValueError("pyscf_ddcosmo_settings_unconfirmed")
    return dict(version=versions[0], scf_conv_tol=1e-10,
                energy_hartree=parsed["source_value"], printed_input_check="matched")


_DDCOSMO_BASES = ("sto-3g", "3-21g", "6-31g*", "def2-svp")


def _ddcosmo_model(model):
    if (set(model) != {"method", "basis", "solvation_model", "epsilon"}
            or model["method"] != "RHF" or model["basis"] not in _DDCOSMO_BASES
            or model["solvation_model"] != "ddCOSMO" or type(model["epsilon"]) not in (float, int)
            or not 1 < model["epsilon"] <= 200):
        raise ValueError("explicit_pyscf_rhf_ddcosmo_model_required")
    return dict(model, epsilon=float(model["epsilon"]))


def _propose_ddcosmo_sources(preview, outputs, read):
    """Suggest exact printed-frame matches. No invented exit code, reuse claim or run template."""
    selection = preview["selection"]
    if len(selection["frame_indices"]) != 2 or not isinstance(outputs, list) or not 1 <= len(outputs) <= 4:
        raise ValueError("two_representatives_and_one_to_four_logs_required")
    rows = [preview["candidates"][i] for i in selection["frame_indices"]]
    if any(not r.get("pyscf_start") or r["pyscf_start"]["spin"] != 0 for r in rows):
        raise ValueError("closed_shell_pyscf_start_required")
    matches, sources, gases = [], {}, {}
    printed = {}
    for pin in outputs:
        if not isinstance(pin, dict) or set(pin) != {"path", "expected_sha256"}:
            raise ValueError("pinned_pyscf_log_required")
        raw, digest = read(pin["path"])
        if digest != pin["expected_sha256"]:
            raise ValueError("pyscf_single_point_revision_mismatch")
        text = raw.decode().replace("\r\n", "\n")
        basis = re.findall(r"^basis = (.+)$", text, re.M)
        eps = re.findall(r"^eps = (.+)$", text, re.M)
        gas = len(outputs) >= 3 and not eps
        if len(basis) != 1 or (not gas and len(eps) != 1):
            raise ValueError("pyscf_ddcosmo_settings_unconfirmed")
        model = (dict(method="RHF", basis=basis[0], environment="gas") if gas else
                 _ddcosmo_model(dict(method="RHF", basis=basis[0], solvation_model="ddCOSMO", epsilon=float(eps[0]))))
        candidates = []
        for row in rows:
            try:
                parsed = (_gas_point if gas else _ddcosmo_log)(text, row["pyscf_start"], model)
            except ValueError as exc:
                if str(exc) == "pyscf_input_geometry_mismatch":
                    continue
                raise
            candidates.append(dict(frame_index=row["frame_index"], candidate_id=row["candidate_id"],
                                   version=parsed["version"]))
            printed[digest] = parsed
        matches.append(dict(**pin, printed_model=model, candidates=candidates))
        if len(candidates) == 1:
            (gases if gas else sources)[candidates[0]["candidate_id"]] = pin
    result = dict(status="unresolved", matches=matches, scientifically_qualified=False)
    solvents = [m["printed_model"] for m in matches if "solvation_model" in m["printed_model"]]
    if (len(sources) + len(gases) == len(outputs)
            and (len(outputs) < 3 or len(gases) == 2)
            and len({m["candidates"][0]["version"] for m in matches}) == 1
            and len({m["printed_model"]["basis"] for m in matches}) == 1
            and all(m == solvents[0] for m in solvents)):
        template = dict(selection=selection, electronic_model=solvents[0], sources=sources)
        if gases:
            template["gas_sources"] = gases
        if "gas_frame_sources" in preview and len(printed) == len(outputs) == 3:
            # Only a gap in the supplied records. Nothing here proves a job did not run.
            missing, = (row for row in rows if row["candidate_id"] not in sources)
            result["missing_solvent_candidate"] = dict(
                frame_index=missing["frame_index"], candidate_id=missing["candidate_id"],
                gas_source=gases[missing["candidate_id"]], printed_model=solvents[0],
                scope="unmatched_in_supplied_outputs_only", exit_codes_verified=False,
            )
        if "gas_frame_sources" in preview and len(printed) == len(outputs) == 4:
            # These are readings from four uniquely matched logs, not verified job receipts.
            observations = []
            for row in rows:
                key = row["candidate_id"]
                gas, solvent = gases[key], sources[key]
                observations.append(dict(frame_index=row["frame_index"], candidate_id=key,
                                         **solvent, **printed[solvent["expected_sha256"]],
                                         gas_point={**gas, **printed[gas["expected_sha256"]]}))
            a, b = observations
            if a["gas_point"]["scf_conv_tol"] == b["gas_point"]["scf_conv_tol"]:
                result["printed_gap_preview"] = dict(
                    **_gas_comparison(selection["frame_indices"], _gap(a["gas_point"], b["gas_point"]), _gap(a, b)),
                    observations=observations, electronic_model=solvents[0], exit_codes_verified=False,
                    quantity="printed_fixed_geometry_electronic_energy_only", thermal_corrections_applied=False,
                    scientifically_qualified=False,
                )
        result.update(status="review_source_candidates", review_template=template,
                      next_action="verify_origin_model_and_add_actual_exit_code_to_each_source_before_replay")
    else:
        result["reason"] = "unique_frame_matches_and_common_model_required"
    return result


def _ddcosmo_template(fragment, model):
    import json

    return dict(server="local-runtime", tool="local_run_python_env", arguments=dict(
        code=_DDCOSMO_SP, args=[json.dumps(fragment), json.dumps(model)], expected_outputs=["ddcosmo.log"],
    ))


def gas_frequency_record(raw, conditions):
    """One printed RHF geometry and a consistent gradient, mode and RRHO record."""
    try:
        text = raw.decode().replace("\r\n", "\n")
        if (conditions.get("method") != "RHF" or conditions.get("spin") != 0
                or conditions.get("charge") is None or not conditions.get("basis")):
            return dict(reason="single_closed_shell_rhf_record_required")
        rows = re.findall(r"^\[INPUT\][ \t]*[0-9]+[ \t]+(.+)$", text, re.M)
        atoms = []
        for row in rows:
            fields = row.split()
            if len(fields) < 5 or fields[0] not in atomic_numbers or fields[0] == "X":
                return dict(reason="pyscf_atomic_coordinates_required")
            atoms.append([fields[0], list(map(float, fields[1:4]))])
        modes = printed_mode_inventory(raw)
        fragment = dict(atom=atoms, unit="Angstrom", charge=conditions["charge"], spin=0)
        model = dict(method="RHF", basis=conditions["basis"])
        point = _gas_point(text, fragment, model)
        thermal, _ = _thermal(text, [a[0] for a in atoms], point["energy_hartree"])
        if min(modes) <= 0 or not all(math.isfinite(v) for _, xyz in atoms for v in xyz):
            return dict(reason="review_gas_geometry_and_modes")
    except (ValueError, OverflowError, StopIteration):
        return dict(reason="review_original_gas_rhf_geometry_gradient_and_frequency_record")
    return dict(fragment=fragment, modes=modes, model=model, point=point, thermal=thermal)


def gas_structure_preview(raw, conditions, params, *, read):
    """A single printed RHF geometry, not an inferred ensemble or a solvent free energy."""
    record = gas_frequency_record(raw, conditions)
    if "reason" in record:
        return record
    fragment, modes, model, point = (record[k] for k in ("fragment", "modes", "model", "point"))
    pin = dict(expected_sha256=hashlib.sha256(raw).hexdigest(), fragment_sha256=fragment_hash(fragment),
               environment="gas")
    result = dict(pyscf_fragment=fragment, atom_map=list(range(len(fragment["atom"]))), mode_count=len(modes),
                  target="aqueous_fixed_geometry_electronic_energy", thermal_correction_reused=False)
    if model["basis"] not in _DDCOSMO_BASES:
        return dict(**result, reason="original_basis_not_supported_for_ddcosmo_preview")
    if params is None:
        return dict(**result, parameters_template=dict(
            **pin, exit_code=None, electronic_model=dict(**model, solvation_model=None, epsilon=None),
        ))
    if (not isinstance(params, dict) or set(params) - {"solvent_source"} != {*pin, "exit_code", "electronic_model"}
            or any(params[k] != v for k, v in pin.items())
            or type(params["exit_code"]) is not int or params["exit_code"] != 0):
        return dict(**result, reason="pyscf_pinned_successful_final_geometry_required")
    target = params["electronic_model"]
    if not isinstance(target, dict) or target.get("basis") != model["basis"]:
        return dict(**result, reason="same_rhf_basis_required")
    try:
        target = _ddcosmo_model(target)
    except ValueError as exc:
        return dict(**result, reason=str(exc))
    result.update(electronic_model=target, fragment_sha256=pin["fragment_sha256"])
    if "solvent_source" not in params:
        return dict(**result, run_template=_ddcosmo_template(fragment, target),
                    solvent_source_template=dict(path=None, expected_sha256=None, exit_code=None))
    # An offered log replaces, never accompanies, a suggestion to compute again.
    source = params["solvent_source"]
    if not isinstance(source, dict) or not isinstance(source.get("path"), str) or set(source) - {
        "path", "expected_sha256", "exit_code",
    }:
        return dict(**result, reason="pyscf_solvent_source_required")
    exit_code = source.get("exit_code")
    if exit_code is not None and (type(exit_code) is not int or exit_code != 0):
        return dict(**result, reason="pyscf_single_point_failed")
    lookup = source.get("expected_sha256") is None or exit_code is None
    try:
        if lookup:
            solvent_raw, digest = read(source["path"])
            if source.get("expected_sha256") not in (None, digest):
                raise ValueError("pyscf_single_point_revision_mismatch")
            solvent = _ddcosmo_log(solvent_raw.decode(), fragment, target)
        else:
            solvent = _point_observation(read, source, fragment, target)
        if solvent["version"] != point["version"]:
            raise ValueError("same_version_pyscf_outputs_required")
    except ValueError as exc:
        reason = str(exc) if re.fullmatch(r"[a-z_]+", str(exc)) else "invalid_pyscf_solvent_output"
        return dict(**result, reason=reason)
    if lookup:
        return dict(**result, reason="pyscf_pinned_solvent_receipt_required",
                    solvent_source_template=dict(path=source["path"], expected_sha256=digest, exit_code=exit_code))
    return dict(**result, electronic_comparison=dict(
        quantity="fixed_geometry_electronic_energy_only", scientifically_qualified=False,
        population_inferred=False, gas_point=dict(**point, sha256=pin["expected_sha256"]), water_point=solvent,
        water_minus_gas_kj_mol=(solvent["energy_hartree"] - point["energy_hartree"]) * _JMOL / 1000,
    ))


def gas_pair_preview(source_path, params, review, read):
    """Rebuild two XYZ frames in memory from pinned final RHF frequency records."""
    from chem_compute_core.molecular_candidates import reviewed_candidates

    pins = params.pop("gas_frame_sources")
    gas_only = review is None
    if gas_only:
        temperature = params.pop("temperature_k", None)
        if (params.pop("environment", None) != "gas" or type(temperature) not in (int, float)
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("confirm_gas_environment_and_target_temperature")
    if (not isinstance(pins, list) or len(pins) != 2 or not (gas_only or isinstance(review, dict))
            or params.get("review_only") is not True or params.get("multiplicity") != 1
            or params.keys() - {"review_only", "smiles", "charge", "multiplicity", "rmsd_angstrom",
                                "symmetry_aware", "atom_maps"}):
        raise ValueError("pinned_pyscf_gas_pair_review_required")
    bound = pins if gas_only else review.get("unassigned_outputs")
    if bound is None and isinstance(review.get("gas_sources"), dict):
        bound = [dict(path=p["path"], expected_sha256=p["expected_sha256"]) for p in review["gas_sources"].values()]
    if not isinstance(bound, list):
        raise ValueError("pinned_pyscf_gas_pair_review_required")
    lines, records = [], []
    for pin in pins:
        if (not isinstance(pin, dict) or set(pin) != {"path", "expected_sha256"}
                or not isinstance(pin["path"], str) or not pin["path"].lower().endswith((".log", ".out", ".txt"))
                or pin not in bound):
            raise ValueError("pinned_pyscf_gas_pair_review_required")
        raw, digest = read(pin["path"])
        if digest != pin["expected_sha256"]:
            raise ValueError("pyscf_single_point_revision_mismatch")
        basis = re.findall(rb"^basis = ([^\r\n]+)\r?$", raw, re.M)
        info = dict(method="RHF", charge=params["charge"], spin=0,
                    basis=basis[0].decode() if len(basis) == 1 else None)
        record = gas_frequency_record(raw, info)
        if "reason" in record:
            raise ValueError(record["reason"])
        records.append(record)
        atoms = record["fragment"]["atom"]
        lines.extend([str(len(atoms)), digest])
        lines.extend(" ".join([symbol, *map(str, xyz)]) for symbol, xyz in atoms)
    if pins[0]["path"] != source_path or pins[0]["expected_sha256"] == pins[1]["expected_sha256"]:
        raise ValueError("independent_pyscf_gas_pair_required")
    raw = ("\n".join(lines) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    rows, metadata = reviewed_candidates(raw, digest, params, pyscf_starts=True)
    if metadata["selection"]["frame_indices"] != [0, 1]:
        raise ValueError("two_distinct_gas_representatives_required")
    if gas_only:
        a, b = records
        if (a["model"] != b["model"] or any(a["point"][k] != b["point"][k] for k in ("version", "scf_conv_tol"))
                or any(r["thermal"]["temperature"] != temperature or r["thermal"]["pressure"] != 1
                       for r in records)):
            raise ValueError("matching_pyscf_model_temperature_and_one_atm_required")
        observations = [
            dict(**pin, frame_index=row["frame_index"], candidate_id=row["candidate_id"],
                 printed_g_hartree=record["thermal"]["freeenergy"], mode_count=len(record["modes"]),
                 rotational_symmetry_number=record["thermal"]["rotational_symmetry_number"])
            for pin, row, record in zip(pins, rows, records, strict=True)
        ]
        metadata["printed_electronic_preview"] = dict(
            observations=[dict(**pin, frame_index=row["frame_index"], candidate_id=row["candidate_id"],
                               energy_hartree=record["point"]["energy_hartree"], exit_code=None)
                          for pin, row, record in zip(pins, rows, records, strict=True)],
            model=a["model"], second_minus_first_kj_mol=_gap(a["point"], b["point"]),
            quantity="printed_gas_electronic_only", exit_codes_verified=False, population_inferred=False,
            scientifically_qualified=False,
        )
        metadata["printed_gibbs_preview"] = dict(
            observations=observations, temperature_k=temperature, pressure_atm=1, model=a["model"],
            second_minus_first_kj_mol=(b["thermal"]["freeenergy"] - a["thermal"]["freeenergy"]) * _JMOL / 1000,
            quantity="printed_gas_rrho_gibbs_only", exit_codes_verified=False, population_inferred=False,
            scientifically_qualified=False,
        )
    return dict(status="ok", result=dict(**metadata, status="complete", engine="pyscf", candidates=rows,
                                         gas_frame_sources=pins, derived_xyz_sha256=digest, scientifically_qualified=False))


def _gap(first, second):
    return (second["energy_hartree"] - first["energy_hartree"]) * _JMOL / 1000


def _gas_comparison(indices, gap, solvent):
    return dict(
        frame_indices=indices, gas_second_minus_first_kj_mol=gap,
        solvent_second_minus_first_kj_mol=solvent, solvent_minus_gas_gap_kj_mol=solvent-gap,
        population_inferred=False,
        next_action="verify_phase_specific_minima_frequencies_degeneracy_temperature_and_standard_states",
    )


def solvent_pair(preview, policy, read):
    """Review only two selected closed-shell fixed geometries, never gas thermal corrections."""
    if isinstance(policy, dict) and set(policy) == {"unassigned_outputs"}:
        return _propose_ddcosmo_sources(preview, policy["unassigned_outputs"], read)
    selection, model = policy["selection"], policy["electronic_model"]
    indices = selection["frame_indices"]
    if (set(policy) - {"selection", "electronic_model", "sources", "gas_sources"}
            or set(selection) != {"frame_indices", "review_sha256"}
            or selection["review_sha256"] != preview["selection"]["review_sha256"]
            or not isinstance(indices, list) or len(indices) != 2
            or any(type(i) is not int or i not in preview["selection"]["frame_indices"] for i in indices)
            or indices[0] == indices[1]):
        raise ValueError("two_distinct_reviewed_pyscf_representatives_required")
    model = _ddcosmo_model(model)
    candidates = [preview["candidates"][i] for i in indices]
    receipts = policy.get("sources", {})
    if not isinstance(receipts, dict) or set(receipts) - {c["candidate_id"] for c in candidates}:
        raise ValueError("unexpected_pyscf_single_point_source")
    gas = policy.get("gas_sources")
    if "gas_sources" in policy and (not isinstance(gas, dict) or not receipts
                                    or set(gas) != {c["candidate_id"] for c in candidates}):
        raise ValueError("two_gas_and_one_or_two_solvent_receipts_required")
    observations = []
    for row in candidates:
        fragment = row.get("pyscf_start")
        if not fragment or fragment["spin"] != 0:
            raise ValueError("closed_shell_pyscf_start_required")
        key = row["candidate_id"]
        result = dict(frame_index=row["frame_index"], candidate_id=key, fragment_sha256=fragment_hash(fragment))
        if key not in receipts:
            result["run_template"] = _ddcosmo_template(fragment, model)
        else:
            result.update(_point_observation(read, receipts[key], fragment, model))
        if gas:
            point = _point_observation(read, gas[key], fragment, model, gas=True)
            if key in receipts and point["version"] != result["version"]:
                raise ValueError("same_version_pyscf_outputs_required")
            result["gas_point"] = point
        observations.append(result)
    report = dict(status="awaiting_outputs", electronic_model=model, observations=observations,
                  quantity="fixed_geometry_electronic_energy_only", scientifically_qualified=False,
                  population_inferred=False, thermal_corrections_applied=False)
    a, b = observations
    if gas:
        first, second = a["gas_point"], b["gas_point"]
        if first["version"] != second["version"]:
            raise ValueError("same_version_pyscf_outputs_required")
        if first["sha256"] == second["sha256"] or first["scf_conv_tol"] != second["scf_conv_tol"]:
            raise ValueError("independent_same_tolerance_gas_points_required")
        report["gas_second_minus_first_kj_mol"] = _gap(first, second)
    if len(receipts) == 2:
        if a["version"] != b["version"] or a["sha256"] == b["sha256"]:
            raise ValueError("independent_same_version_pyscf_outputs_required")
        report.update(status="complete", second_minus_first_kj_mol=_gap(a, b))
        if gas:
            report["gas_comparison"] = _gas_comparison(
                indices, report["gas_second_minus_first_kj_mol"], report["second_minus_first_kj_mol"],
            )
    return report
