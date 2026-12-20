"""Pure parsing of existing VASPKIT and VTST text outputs."""
from __future__ import annotations

from pathlib import Path

from chem_mcp_shared import JsonDict
from mcp_operation_values import parse_float_values as parse_float_values


def parse_vaspkit_doscar(path: Path) -> JsonDict:
    if not path.exists():
        return {"exists": False, "path": str(path), "point_count": 0, "fermi_energy": None}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_values = parse_float_values(lines[5]) if len(lines) > 5 else []
    point_count = int(header_values[2]) if len(header_values) >= 3 else max(0, len(lines) - 6)
    fermi = header_values[3] if len(header_values) >= 4 else None
    numeric_rows = [line for line in lines[6:] if len(parse_float_values(line)) >= 2]
    return {
        "exists": True,
        "path": str(path),
        "point_count": min(point_count, len(numeric_rows)) if point_count else len(numeric_rows),
        "fermi_energy": fermi,
    }


def parse_vaspkit_eigenval(path: Path) -> JsonDict:
    if not path.exists():
        return {"exists": False, "path": str(path), "band_gap": None}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = [values for line in lines[6:] if len(values := parse_float_values(line)) >= 3]
    occupied = [values[1] for values in rows if values[-1] > 0.5]
    unoccupied = [values[1] for values in rows if values[-1] <= 0.5]
    band_gap = min(unoccupied) - max(occupied) if occupied and unoccupied else None
    return {"exists": True, "path": str(path), "row_count": len(rows), "band_gap": band_gap}


def parse_max_force_from_text(text: str) -> float | None:
    from chem_compute_vasp.force_metrics import ForceMetrics

    metrics = ForceMetrics(capture_final_step=True)
    metrics.consume(text)
    return metrics.result()["max_force_ev_per_ang"] if metrics.latest_complete else None


def parse_vtst_neb(workdir: Path) -> JsonDict:
    from chem_compute_vasp.force_metrics import ForceMetrics
    from chem_compute_vasp.neb_profile import sampled_neb_profile

    image_dirs, profile = sampled_neb_profile(workdir, require_incar=False)
    images = []
    for image_dir in image_dirs:
        outcar = image_dir / "OUTCAR"
        force = None
        if outcar.is_file():
            # Ignore unrelated six-column tables, early peaks and unfinished force blocks.
            metrics = ForceMetrics(capture_final_step=True)
            with outcar.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    metrics.consume_line(line)
            if metrics.latest_complete:
                force = metrics.result()["max_force_ev_per_ang"]
        images.append(
            {
                "image": image_dir.name,
                "has_poscar": (image_dir / "POSCAR").is_file(),
                "has_oszicar": (image_dir / "OSZICAR").is_file(),
                "has_outcar": outcar.is_file(),
                "max_force": force,
            }
        )
    return {
        "workdir": str(workdir),
        "image_count": len(image_dirs),
        "images": images,
        **profile,
    }
