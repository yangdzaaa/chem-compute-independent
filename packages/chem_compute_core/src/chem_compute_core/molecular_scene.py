"""Serializable molecular scenes and headless PNG/PDF/SVG/GIF rendering."""
from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from chem_compute_core.molecular_analysis import identity
from chem_compute_core.scientific_plot import Finite, PlotModel, PlotStyle, Positive


class SceneCamera(PlotModel):
    elevation: Finite = 25
    azimuth: Finite = -60
    roll: Finite = 0
    projection: Literal["orthographic", "perspective"] = "orthographic"
    zoom: Positive = 1


class SceneAtomStyle(PlotModel):
    colors: dict[int, str] = Field(default_factory=dict)
    radii_angstrom: dict[int, Positive] = Field(default_factory=dict)
    labels: dict[int, str] = Field(default_factory=dict)
    show_labels: bool = False
    show_bonds: bool = True
    bond_width_pt: Positive = 3
    selected_atoms: list[int] = Field(default_factory=list)


class MolecularScene(PlotModel):
    schema_version: Literal["chem.compute.molecular-scene.v1"] = "chem.compute.molecular-scene.v1"
    scene_id: str
    title: str = ""
    atomnos: list[int]
    frames: list[list[list[Finite]]]
    frame_index: int = 0
    camera: SceneCamera = Field(default_factory=SceneCamera)
    atoms: SceneAtomStyle = Field(default_factory=SceneAtomStyle)
    style: PlotStyle = Field(default_factory=PlotStyle)
    bonds: list[tuple[int, int]] | None = None
    meshes: list[dict[str, Any]] = Field(default_factory=list)
    measurements: list[list[int]] = Field(default_factory=list)
    source: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_scene(self):
        count = len(self.atomnos)
        if not count or not self.frames or len(self.frames) > 10000:
            raise ValueError("bounded_scene_atoms_and_frames_required")
        if any(len(frame) != count or any(len(row) != 3 for row in frame) for frame in self.frames):
            raise ValueError("scene_frame_atom_inventory_mismatch")
        if not 0 <= self.frame_index < len(self.frames) or any(not 1 <= n <= 118 for n in self.atomnos):
            raise ValueError("invalid_scene_frame_or_atomic_number")
        indices = [*self.atoms.selected_atoms, *self.atoms.colors, *self.atoms.labels, *self.atoms.radii_angstrom]
        indices.extend(i for bond in self.bonds or [] for i in bond)
        indices.extend(i for measurement in self.measurements for i in measurement)
        if any(not 0 <= i < count for i in indices) or any(len(m) not in {2, 3, 4} for m in self.measurements):
            raise ValueError("scene_atom_selection_out_of_range")
        return self

    def identity(self) -> str:
        return identity(self.model_dump(mode="json"))


def render_scene(scene: MolecularScene, *, format: str = "png", dpi: int = 120,
    frame_index: int | None = None) -> bytes:
    from ase import Atoms
    from ase.data import chemical_symbols, covalent_radii
    from ase.data.colors import jmol_colors
    from ase.neighborlist import neighbor_list
    from matplotlib import colormaps, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if format not in {"png", "pdf", "svg"} or type(dpi) is not int or not 72 <= dpi <= 1200:
        raise ValueError("unsupported_scene_export")
    positions = np.asarray(scene.frames[scene.frame_index if frame_index is None else frame_index])
    page, style = scene.style.page, scene.style
    with rc_context({"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": scene.identity()}):
        figure = Figure(figsize=(page.width_mm / 25.4, page.height_mm / 25.4), facecolor=page.background)
        FigureCanvasAgg(figure)
        axes = figure.add_axes([page.left_mm / page.width_mm, page.bottom_mm / page.height_mm,
            (page.width_mm - page.left_mm - page.right_mm) / page.width_mm,
            (page.height_mm - page.bottom_mm - page.top_mm) / page.height_mm], projection="3d")
        axes.set_proj_type("ortho" if scene.camera.projection == "orthographic" else "persp")
        axes.view_init(elev=scene.camera.elevation, azim=scene.camera.azimuth, roll=scene.camera.roll)
        colors = [scene.atoms.colors.get(i, jmol_colors[z]) for i, z in enumerate(scene.atomnos)]
        radius = [scene.atoms.radii_angstrom.get(i, float(covalent_radii[z]) * .4) for i, z in enumerate(scene.atomnos)]
        font = FontProperties(family=style.annotation_font.family, size=style.annotation_font.size_pt)
        atom_collection = axes.scatter(*positions.T, s=np.asarray(radius)**2 * 700, c=colors, depthshade=True,
            edgecolors=["#FF9900" if i in scene.atoms.selected_atoms else "#111111" for i in range(len(positions))])
        bonds = scene.bonds
        if bonds is None and scene.atoms.show_bonds:
            atoms = Atoms(numbers=scene.atomnos, positions=positions)
            first, second = neighbor_list("ij", atoms, [covalent_radii[z] * 1.15 for z in scene.atomnos])
            bonds = [(int(i), int(j)) for i, j in zip(first, second, strict=True) if i < j]
        if scene.atoms.show_bonds:
            for i, j in bonds or []:
                axes.plot(*positions[[i, j]].T, color="#555555", linewidth=scene.atoms.bond_width_pt)
        for i, position in enumerate(positions):
            label = scene.atoms.labels.get(i) or (f"{chemical_symbols[scene.atomnos[i]]}{i + 1}" if scene.atoms.show_labels else "")
            if label:
                axes.text(*position, label, fontproperties=font)
        atoms = Atoms(numbers=scene.atomnos, positions=positions)
        for selection in scene.measurements:
            value = atoms.get_distance(*selection) if len(selection) == 2 else atoms.get_angle(*selection) if len(selection) == 3 else atoms.get_dihedral(*selection)
            unit = "Å" if len(selection) == 2 else "°"
            axes.plot(*positions[selection].T, color="#515151", linestyle="--", linewidth=1.5)
            axes.text(*positions[selection].mean(axis=0), f"{value:.3f} {unit}", fontproperties=font)
        extents = [positions]
        for mesh in scene.meshes:
            vertices, faces = np.asarray(mesh["vertices"], dtype=float), np.asarray(mesh["faces"], dtype=int)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError("invalid_scene_triangle_mesh")
            triangles = vertices[faces]
            collection = Poly3DCollection(triangles, alpha=float(mesh.get("opacity", .65)), linewidths=0)
            mapping = mesh.get("mapping_values")
            if mapping is not None:
                values = np.asarray([np.nan if v is None else v for v in mapping], dtype=float)
                face_values = values[faces].mean(axis=1)
                bound = float(np.nanmax(np.abs(values))) or 1.0
                scalar = ScalarMappable(cmap=colormaps[mesh.get("colormap", "coolwarm")], norm=Normalize(-bound, bound))
                collection.set_facecolors(scalar.to_rgba(face_values))
                bar = figure.colorbar(scalar, ax=axes, shrink=.6, pad=.02)
                bar.set_label(mesh.get("mapping_unit") or "Scalar", fontproperties=font)
                for tick in bar.ax.get_yticklabels():
                    tick.set_fontproperties(font)
            else:
                collection.set_facecolor(mesh.get("color", "#0072B2"))
            axes.add_collection3d(collection)
            extents.append(vertices)
        all_points = np.concatenate(extents)
        center = (all_points.max(axis=0) + all_points.min(axis=0)) / 2
        half = max(float(np.ptp(all_points, axis=0).max()) * .65, 1.0) / scene.camera.zoom
        view_points = min(page.width_mm - page.left_mm - page.right_mm,
            page.height_mm - page.top_mm - page.bottom_mm) * 72 / 25.4
        atom_collection.set_sizes((np.asarray(radius) * view_points / half * .65)**2)
        for dim, value in zip("xyz", center, strict=True):
            getattr(axes, "set_" + dim + "lim")(value - half, value + half)
        axes.set_box_aspect((1, 1, 1))
        axes.set_axis_off()
        axes.set_title(scene.title, fontproperties=FontProperties(family=style.title_font.family, size=style.title_font.size_pt))
        output = io.BytesIO()
        metadata = {"CreationDate": None, "ModDate": None} if format == "pdf" else {"Date": None} if format == "svg" else {}
        try:
            figure.savefig(output, format=format, dpi=dpi, facecolor=page.background, metadata=metadata)
            return output.getvalue()
        finally:
            figure.clear()


def render_animation(scene: MolecularScene, *, duration_ms: int = 80, dpi: int = 72,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int, int], None] | None = None) -> bytes:
    from PIL import Image

    if len(scene.frames) > 360 or not 10 <= duration_ms <= 10000:
        raise ValueError("animation_frame_or_duration_limit")
    images = []
    try:
        for index in range(len(scene.frames)):
            if cancelled():
                raise ValueError("animation_cancelled")
            with Image.open(io.BytesIO(render_scene(scene, dpi=dpi, frame_index=index))) as image:
                images.append(image.convert("RGB"))
            if progress:
                progress(index + 1, len(scene.frames))
        output = io.BytesIO()
        images[0].save(output, format="GIF", save_all=True, append_images=images[1:],
            duration=duration_ms, loop=0, optimize=False, disposal=2)
        return output.getvalue()
    finally:
        for image in images:
            image.close()
