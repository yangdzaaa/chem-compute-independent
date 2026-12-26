"""Local kMC backend probes and provenance receipts."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

from .lattice_kmc_model import digest

BACKEND_PROBE_VERSION = "chem.compute.lattice-kmc-backend-probe.v1"
INPUT_RECEIPT_VERSION = "chem.compute.lattice-kmc-input-receipt.v1"
NATIVE_BACKENDS = ("kmos", "kmcos")

_BACKENDS = (
    {
        "id": "internal",
        "label": "Chem Compute in-tree rejection-free SSA",
        "module": "chem_compute_campaign.lattice_kmc",
        "distribution": None,
        "commands": (),
        "capabilities": (
            "periodic_lattice",
            "multi_site_events",
            "directed_edges",
            "local_interactions",
            "finite_inventory_feedback",
            "checkpoint_resume",
            "replica_statistics",
        ),
    },
    {
        "id": "kmos",
        "label": "kmos",
        "module": "kmos",
        "distribution": "python-kmos",
        "commands": ("kmos",),
        "capabilities": ("lattice_kmc", "model_compilation"),
    },
    {
        "id": "kmcos",
        "label": "kmcos",
        "module": "kmcos",
        "distribution": "kmcos",
        "commands": ("kmcos",),
        "capabilities": ("lattice_kmc", "model_compilation"),
    },
    {
        "id": "zacros",
        "label": "Zacros",
        "module": None,
        "distribution": None,
        "commands": ("zacros", "zacros.x"),
        "capabilities": ("lattice_kmc", "cluster_expansion"),
        "license": {
            "distribution_model": "publisher_license_required",
            "source": "https://zacros.org/software/obtain-zacros",
        },
    },
    {
        "id": "kmclib",
        "label": "KMCLib",
        "module": "KMCLib",
        "distribution": "KMCLib",
        "commands": (),
        "capabilities": ("lattice_kmc", "event_catalog"),
        "license": {
            "distribution_model": "upstream_open_source",
            "upstream_license": "GPL-3.0",
            "source": "https://github.com/leetmaa/KMCLib#license-and-copying",
        },
    },
)


def _candidate_command(name: str, environ: dict[str, str]) -> str | None:
    path = shutil.which(name, path=environ.get("PATH"))
    if path:
        return str(Path(path).absolute())
    for root in (
        Path.home() / "Python" / "bin",
        Path.home() / ".local" / "bin",
    ):
        candidate = root / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _command_version(path: str) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, type(exc).__name__
    text = (result.stdout or result.stderr or "").strip().splitlines()
    if result.returncode:
        return None, f"version_command_exit_{result.returncode}"
    return (text[0][:200] if text else None), None


def _interpreter(backend, command):
    if not command:
        return None
    launcher = Path(command).absolute()
    for candidate in (
        launcher.parent / "python",
        launcher.resolve().parent / "python",
        launcher.parent.parent / "tools" / backend / "bin" / "python",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    if importlib.util.find_spec(backend):
        return sys.executable
    return None


def native_runtime(backend):
    command = _candidate_command(backend, dict(os.environ))
    return command, _interpreter(backend, command)


def probe_backends(*, environ: dict[str, str] | None = None) -> dict:
    """Return local installation evidence without installing or running a model."""

    environ = dict(os.environ if environ is None else environ)
    rows = []
    for specification in _BACKENDS:
        module = specification["module"]
        importable = bool(module and importlib.util.find_spec(module))
        distribution = specification["distribution"]
        distribution_version = None
        installed_license = None
        if distribution:
            with suppress(importlib.metadata.PackageNotFoundError):
                metadata = importlib.metadata.metadata(distribution)
                distribution_version = metadata.get("Version")
                installed_license = metadata.get("License-Expression")
        backend = specification["id"]
        command_path = None
        command_version = None
        probe_error = None
        for command in specification["commands"]:
            command_path = _candidate_command(command, environ)
            if command_path:
                if backend != "zacros":
                    command_version, probe_error = _command_version(command_path)
                break
        available = backend == "internal" or importable or command_path is not None
        native = backend in NATIVE_BACKENDS
        license_evidence = None
        if "license" in specification:
            license_evidence = {
                **specification["license"],
                "local_entitlement": "unknown" if backend == "zacros" else "not_assessed",
                "installed_license_expression": installed_license,
            }
        rows.append(
            {
                "id": specification["id"],
                "label": specification["label"],
                "status": "available" if available else "unavailable",
                "importable": importable,
                "distribution_version": distribution_version,
                "command_path": command_path,
                "command_version": command_version,
                "probe_error": probe_error,
                "installation_evidence": "detected" if available else "not_detected",
                "runtime_status": "available" if backend == "internal" else "unknown",
                "license_evidence": license_evidence,
                "capabilities": list(specification["capabilities"]),
                "adapter": (
                    "in_tree" if backend == "internal" else
                    "finite_cell" if native else "probe_only"
                ),
                "local_launcher_and_interpreter_visible": (
                    bool(_interpreter(backend, command_path)) if native else None
                ),
                "qualification": "probe_only",
            }
        )
    return {
        "contract_version": BACKEND_PROBE_VERSION,
        "host": os.uname().sysname if hasattr(os, "uname") else None,
        "backends": rows,
        "available": [row["id"] for row in rows if row["status"] == "available"],
        "native_execution_supported": list(NATIVE_BACKENDS),
        "caveats": [
            "The probe does not execute a model or verify the compiler and runtime.",
            "Kmos and kmcos finite-cell runs require an explicit backend selection.",
        ],
    }


def input_receipt(
    document: dict, options: dict, *, backend_capabilities: dict | None = None,
    solver: str = "direct-ssa.binary-sum-tree.v1",
) -> dict:
    """Build a compact, serialisable identity receipt for kMC/MKM/DFT handoff."""

    model_digest = digest(document)
    network = document.get("network")
    sources = set()
    evidence_kinds = set()
    rate_sources = []
    for rule in document.get("rules", []):
        rate = rule.get("rate", {})
        if rate.get("source"):
            sources.add(rate["source"])
        if rate.get("evidence_kind"):
            evidence_kinds.add(rate["evidence_kind"])
        local_balance = rule.get("local_balance") or {}
        if local_balance.get("source"):
            sources.add(local_balance["source"])
        rate_sources.append(
            {
                "rule_id": rule.get("id"),
                "pathway": rule.get("pathway"),
                "mode": rate.get("mode"),
                "source": rate.get("source") or rate.get("mapping_source"),
                "evidence_kind": rate.get("evidence_kind"),
                "transition_state": rate.get("ts"),
                "local_balance_source": local_balance.get("source"),
            }
        )
    if network:
        sources.add(network.get("source", ""))
        evidence_kinds.add(network.get("evidence_kind", ""))
    capability_digest = digest(backend_capabilities) if backend_capabilities else None
    payload = {
        "contract_version": INPUT_RECEIPT_VERSION,
        "model_input_sha256": model_digest,
        "document_contract_version": document.get("contract_version"),
        "solver": solver,
        "requested_backend": options.get("backend", "internal"),
        "options_sha256": digest(options),
        "network_input_sha256": digest(network["document"]) if network else None,
        "sources": sorted(value for value in sources if value),
        "evidence_kinds": sorted(value for value in evidence_kinds if value),
        "rate_sources": rate_sources,
        "backend_capabilities_sha256": capability_digest,
    }
    if network and network.get("che") is not None:
        payload["che_sha256"] = digest(network["che"])
        payload["che_reference_ref"] = network["che"]["reference_ref"]
    if network and network.get("potential_response") is not None:
        potential = network["potential_response"]
        payload["potential_response_sha256"] = digest(potential)
        payload["potential_energy_point_sources"] = [point["evidence"] for point in potential["points"]]
    if network and network.get("potential_protocol") is not None:
        protocol = network["potential_protocol"]
        payload["potential_protocol_sha256"] = digest(protocol)
        payload["potential_protocol_source"] = protocol["evidence"]
    return {**payload, "receipt_sha256": digest(payload)}
