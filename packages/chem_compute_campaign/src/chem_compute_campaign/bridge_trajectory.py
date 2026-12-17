"""Project one producer extxyz page into a bounded, indexed geometry handoff."""

import math
from io import StringIO
from itertools import pairwise
from typing import Annotated, Literal

import numpy as np
from ase.io import iread
from pydantic import ConfigDict, Field

from .bridge_snapshot import _digest, _encode
from .kinetic_handoff import Input, Name

Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Offset = Annotated[int, Field(ge=0)]


class _Receipt(Input):
    model_config = ConfigDict(str_strip_whitespace=False)
    path: Name
    sha256: Sha256


class _PageValue(Input):
    model_config = ConfigDict(str_strip_whitespace=False)
    offset: Offset
    next_offset: Offset | None
    total: Annotated[int, Field(gt=0)]
    extxyz: Annotated[str, Field(min_length=1)]


class _Page(Input):
    model_config = ConfigDict(extra="ignore")
    status: Literal["ok"]
    operation: Literal["dynamics"]
    section: Literal["trajectory_extxyz"]
    integrity_scope: Literal["receipt"]
    receipt: _Receipt
    request_sha256: Sha256
    value: _PageValue


class _Source(Input):
    receipt: _Receipt
    request_sha256: Sha256
    total: Annotated[int, Field(gt=0)]


class _Spacing(Input):
    step_interval: Annotated[int, Field(gt=0)]
    frame_interval_fs: Annotated[float, Field(gt=0)]


class _Cursor(_Source):
    atom_mapping_sha256: Sha256
    next_offset: Offset
    last_step: Offset
    last_time_fs: Annotated[float, Field(ge=0)]
    spacing: _Spacing | None


class _TrajectoryBlock(Input):
    page: _Page
    particle_ids: list[int] = Field(min_length=1)
    selection: list[Offset] = Field(default_factory=list, max_length=128)
    cursor: _Cursor | None = None
    include_extxyz: bool = False


def _producer_page(page):
    value = page.value
    end = value.total if value.next_offset is None else value.next_offset
    if not 1 <= end - value.offset <= 128 or (value.next_offset is not None and end >= value.total):
        raise ValueError("trajectory_block_invalid_producer_offsets")
    return (
        dict(
            receipt=page.receipt.model_dump(), request_sha256=page.request_sha256, total=value.total
        ),
        value,
        end,
    )


def _rows(value, end, particle_ids, selection):
    frames = []
    selected = []
    identity = None
    for i, atoms in enumerate(iread(StringIO(value.extxyz), format="extxyz")):
        source_frame = value.offset + i
        if source_frame >= end:
            raise ValueError("trajectory_block_frame_count_mismatch")
        step, time = atoms.info.get("md_step"), atoms.info.get("time_fs")
        names = {k: atoms.info.get(k) for k in ("model_sha256", "parent_id", "trajectory_id")}
        symbols = atoms.get_chemical_symbols()
        pbc = atoms.pbc.tolist()
        source = dict(names, symbols=symbols, pbc=pbc, particle_ids=particle_ids)
        cell = atoms.cell.array
        volume = np.linalg.det(cell)
        if (
            not all(isinstance(v, str) and v for v in names.values())
            or len(names["model_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in names["model_sha256"])
            or atoms.info.get("label_status") != "unlabeled"
            or isinstance(step, (bool, np.bool_))
            or not isinstance(step, (int, np.integer))
            or step < 0
            or isinstance(time, (bool, np.bool_))
            or not isinstance(time, (int, float, np.integer, np.floating))
            or not math.isfinite(time)
            or time < 0
            or len(symbols) != len(particle_ids)
            or not np.isfinite(atoms.positions).all()
            or not np.isfinite(cell).all()
            or not math.isfinite(volume)
            or volume <= 0
            or (identity is not None and source != identity)
        ):
            raise ValueError("trajectory_block_frame_identity_or_geometry_mismatch")
        identity = source
        frames.append((int(step), float(time)))
        if source_frame in selection:
            selected.append(
                (
                    dict(
                        source_frame=source_frame,
                        block_frame=i,
                        step=int(step),
                        time_fs=float(time),
                    ),
                    dict(
                        time_ps=float(time) * 1e-3,
                        particle_ids=particle_ids,
                        symbols=symbols,
                        positions=atoms.positions.tolist(),
                        cell=cell.tolist(),
                    ),
                )
            )
    if len(frames) != end - value.offset:
        raise ValueError("trajectory_block_frame_count_mismatch")
    return frames, selected, identity


def _uniform_grid(frames):
    pairs = list(pairwise(frames))
    if not pairs:
        return None
    (first_step, first_time), (second_step, second_time) = pairs[0]
    step, time = second_step - first_step, second_time - first_time
    if step <= 0 or time <= 0 or any(b <= a or y <= x for (a, x), (b, y) in pairs):
        raise ValueError("trajectory_block_native_clock_must_increase")
    if any(
        b - a != step or not math.isclose(y - x, time, rel_tol=1e-9, abs_tol=1e-9)
        for (a, x), (b, y) in pairs
    ):
        return None
    return step, time


def project_trajectory_block(request):
    if isinstance(request, dict) and request.keys() == {"schema"} and request["schema"] is True:
        return dict(
            status="ok", schema=_TrajectoryBlock.model_json_schema(), can_promote_to_success=False
        )
    cfg = _TrajectoryBlock.model_validate(request)
    source, value, end = _producer_page(cfg.page)
    if len(set(cfg.particle_ids)) != len(cfg.particle_ids):
        raise ValueError("trajectory_block_requires_unique_particle_ids")
    selection = set(cfg.selection)
    if len(selection) != len(cfg.selection) or not selection <= set(range(value.offset, end)):
        raise ValueError("trajectory_block_selection_must_be_unique_in_page")
    frames, selected, identity = _rows(value, end, cfg.particle_ids, selection)
    grid = _uniform_grid(frames)
    signature = dict(
        source, atom_mapping_sha256=_digest(_encode(identity)), next_offset=value.offset
    )
    clock_status = "standalone_page"
    if (cursor := cfg.cursor) is not None:
        cursor_identity = cursor.model_dump(exclude={"last_step", "last_time_fs", "spacing"})
        if value.offset == 0 or cursor_identity != signature:
            raise ValueError("trajectory_block_cursor_requires_same_receipt_and_atom_mapping")
        delta = _uniform_grid([(cursor.last_step, cursor.last_time_fs), frames[0]])
        if cursor.spacing is not None and (
            delta[0] != cursor.spacing.step_interval
            or not math.isclose(
                delta[1], cursor.spacing.frame_interval_fs, rel_tol=1e-9, abs_tol=1e-9
            )
        ):
            raise ValueError("trajectory_block_cursor_native_grid_mismatch")
        clock_status = "previous_page_boundary_checked"
    sha = _digest(value.extxyz.encode())
    index = [dict(row, selection_index=i) for i, (row, _) in enumerate(selected)]
    native = dict(
        first_step=frames[0][0],
        last_step=frames[-1][0],
        first_time_fs=frames[0][1],
        last_time_fs=frames[-1][1],
    )
    handoff_ref = _digest(_encode([signature, sha, [row["source_frame"] for row in index]]))
    return dict(
        status="ok",
        view="trajectory_block",
        source=source,
        trajectory_identity=identity,
        particle_id_basis="caller_supplied_producer_atom_order",
        source_frame_range=[value.offset, end],
        block_frame_count=len(frames),
        coverage="complete_receipt_segment"
        if value.offset == 0 and end == value.total
        else "partial_page",
        complete_trajectory=False,
        materialized=False,
        evidence_kind="unlabeled_geometry",
        clock_status=clock_status,
        native=native,
        block_sha256=sha,
        selection=index,
        handoff=dict(
            source=f"mlp-trajectory-block:{handoff_ref}",
            topology=f"embedded-atom-order:{signature['atom_mapping_sha256']}",
            length_unit="angstrom",
            pbc=identity["pbc"],
            frames=[frame for _, frame in selected],
        ),
        md_aimd_grid=(
            dict(
                first_step=native["first_step"],
                first_time_ps=native["first_time_fs"] * 1e-3,
                step_interval=grid[0],
                frame_interval_fs=grid[1],
            )
            if grid is not None and all(identity["pbc"])
            else None
        ),
        next_cursor=(
            dict(
                signature,
                next_offset=end,
                last_step=native["last_step"],
                last_time_fs=native["last_time_fs"],
                spacing=dict(step_interval=grid[0], frame_interval_fs=grid[1])
                if grid is not None
                else None,
            )
            if value.next_offset is not None
            else None
        ),
        **({"extxyz": value.extxyz} if cfg.include_extxyz else {}),
        can_promote_to_success=False,
    )
