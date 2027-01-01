"""Pure parsing of existing VASPKIT and VTST text outputs."""
from __future__ import annotations

from pathlib import Path

from chem_compute_vasp.electronic_native import parse_doscar, parse_eigenval
from chem_mcp_shared import JsonDict


def parse_vaspkit_doscar(path: Path) -> JsonDict:
    if not path.is_file():
        return {"exists": False, "path": str(path), "point_count": 0, "fermi_energy": None}
    return {"exists": True, **parse_doscar(path)}


def parse_vaspkit_eigenval(path: Path) -> JsonDict:
    if not path.is_file():
        return {"exists": False, "path": str(path), "band_gap": None}
    table = parse_eigenval(path)
    return {"exists": True, "row_count": table["observed_band_rows"], **table}


def parse_max_force_from_text(text: str) -> float | None:
    from chem_compute_vasp.force_metrics import ForceMetrics

    metrics = ForceMetrics(capture_final_step=True)
    metrics.consume(text)
    return metrics.result()["max_force_ev_per_ang"] if metrics.latest_complete else None


def parse_vtst_neb(workdir: Path) -> JsonDict:
    from chem_compute_vasp.force_metrics import ForceMetrics
    from chem_compute_vasp.neb_profile import sampled_neb_profile
    from chem_compute_vasp.neb_review import (
        BandTrace,
        endpoint_frame,
        geometry_review,
        sampled_output_review,
    )

    image_dirs, profile = sampled_neb_profile(workdir, require_incar=False)
    images = []
    peak = profile["path_quality"].get("transition_candidate_index")
    peak_positions = None
    for index, image_dir in enumerate(image_dirs):
        outcar = image_dir / "OUTCAR"
        force = None
        trace = BandTrace()
        evidence = {"outcar_energies_ev": {}}
        if outcar.is_file():
            # Ignore unrelated six-column tables, early peaks and unfinished force blocks.
            metrics = ForceMetrics(capture_final_step=True)
            with outcar.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    metrics.consume_line(line)
                    trace.consume(line, table_complete=metrics.latest_complete)
            if metrics.latest_complete and trace.current_table():
                evidence["outcar_energies_ev"] = trace.ionic_energies()
                if not profile["parser_blockers"] and index in (0, len(image_dirs)-1):
                    evidence["endpoint_force_frame"] = endpoint_frame(image_dir, metrics.last_positions)
                force = metrics.result()["max_force_ev_per_ang"]
                if index == peak:
                    peak_positions = metrics.last_positions
        images.append(
            {
                "image": image_dir.name,
                "has_poscar": (image_dir / "POSCAR").is_file(),
                "has_oszicar": (image_dir / "OSZICAR").is_file(),
                "has_outcar": outcar.is_file(),
                "max_force": force,
                **evidence, **trace.summary(table_complete=force is not None),
            }
        )
    geometry = geometry_review(image_dirs, peak, peak_positions=peak_positions)
    review = sampled_output_review(images, profile, geometry)
    if review["conflicts"]:
        geometry.pop("ts_candidate", None)
    return {
        "workdir": str(workdir),
        "image_count": len(image_dirs),
        "geometry_review": geometry,
        "current_output_review": review,
        "images": images,
        **profile,
    }
