"""In-memory sampled NEB report. Callers own publication and conflict checks."""

import hashlib
from io import BytesIO
from pathlib import Path

from chem_compute_core.scientific_plot import PlotStyle


def report_files(analysis: dict) -> dict[str, bytes]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator, LinearLocator
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    data = analysis["neb_dat"]
    x = [p["reaction_coordinate"] for p in data["points"]]
    y = analysis["relative_energies_ev"]
    unit = " (Å)" if data["coordinate_unit"] else " (as supplied)"
    style = PlotStyle()
    p = style.page
    fig = Figure(figsize=(p.width_mm/25.4, p.height_mm/25.4), facecolor=p.background)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((p.left_mm/p.width_mm, p.bottom_mm/p.height_mm,
                       1-(p.left_mm+p.right_mm)/p.width_mm, 1-(p.bottom_mm+p.top_mm)/p.height_mm))
    ax.plot(x, y, "o-", color="#111111", lw=3, ms=9)
    font = {"fontname": "Arial", "fontsize": style.axis_font.size_pt}
    ax.set_xlabel("Reaction coordinate" + unit, **font)
    ax.set_ylabel("Relative energy (eV)", **font)
    for spine in ax.spines.values():
        spine.set_linewidth(style.axis_width_pt)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LinearLocator(5))
        axis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="both", direction="out", width=style.axis_width_pt,
                   labelsize=style.tick_font.size_pt, labelfontfamily="Arial")
    ax.tick_params(length=style.major_tick_length_pt)
    ax.tick_params(which="minor", length=style.minor_tick_length_pt)
    files = {}
    for fmt in ("png", "pdf"):
        buffer = BytesIO()
        fig.savefig(buffer, format=fmt, dpi=600, facecolor="white", transparent=False)
        files["profile." + fmt] = buffer.getvalue()
    fig.clear()

    book = Workbook()
    sheet = book.active
    sheet.title = "Sampled NEB"
    sheet.freeze_panes = "B2"
    sheet.append(["Image", "Coordinate" + unit, "Energy (eV)", "Relative (eV)", "Tangent (eV/Å)",
                  "Perp. (eV/Å)", "Optimizer max (eV/Å)", "Mean LOOP (s)", "OUTCAR ionic step"])
    for i, point in enumerate(data["points"]):
        image = analysis["images"][i] if analysis["images"] else {}
        latest = image.get("latest_perpendicular_and_optimizer_ev_per_ang") or [None, None]
        sheet.append([i, x[i], point["energy"], f"=C{i+2}-$C$2", point.get("tangent_force_ev_per_ang"),
                      *latest, image.get("mean_loop_seconds"), image.get("latest_ionic_step")])
    end = len(y)+1
    sheet.auto_filter.ref = f"A1:I{end}"
    sheet.append([])
    sheet.append(["Sampled only", "Energy (eV)"])
    sheet.append(["Forward", f"=MAX(C2:C{end})-C2"])
    sheet.append(["Reverse", f"=MAX(C2:C{end})-C{end}"])
    sheet.append(["Reaction", f"=C{end}-C2"])
    sheet.append(["Source", Path(data["path"]).name])
    sheet.append(["Reference", "First image"])
    if review := analysis.get("current_output_review"):
        sheet.append(["Current output binding", "Unverified; sampled profile only"])
        for issue in review["conflicts"]:
            sheet.append(["Review", issue])
        for key in ("behind_highest_step", "missing_current_force_pair", "endpoint_position_conflicts"):
            if review[key]:
                sheet.append([key, ", ".join(review[key])])
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 27
        for cell in column:
            if cell.row in (1, end+2):
                cell.font = Font(name="Arial", bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="184461")
            elif cell.column > 1 and cell.data_type in ("n", "f"):
                cell.number_format = "0.000000"
    buffer = BytesIO()
    book.save(buffer)
    files["profile.xlsx"] = buffer.getvalue()
    candidate = analysis["geometry_review"].get("ts_candidate")
    if candidate:
        source = Path(candidate["source"])
        if source.is_symlink() or source.parent.is_symlink():
            raise ValueError("candidate_source_changed")
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != candidate["sha256"]:
            raise ValueError("candidate_source_changed")
        files["TS-candidate.vasp"] = raw
    return files
