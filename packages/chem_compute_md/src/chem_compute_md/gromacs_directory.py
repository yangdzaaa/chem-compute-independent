"""Read staged GROMACS pipeline evidence without submitting or inferring job liveness."""

import hashlib
import math
import os
import re
from pathlib import Path

from .stage_chain import _settings, _trajectory


def _file(root, name):
    path = root / name
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or unsafe {name}")
    return path


def _text(root, name):
    with _file(root, name).open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError(f"oversized {name}")
    return data.decode()


def _verify(root, receipt, names):
    """Verify only caller-selected local basenames, not arbitrary paths listed in receipts."""
    rows = _text(root, receipt).splitlines()
    verified = {}
    for name in names:
        with _file(root, name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if rows.count(f"{digest}  {name}") != 1 or sum(r.endswith(f"  {name}") for r in rows) != 1:
            raise ValueError(f"{receipt} mismatch: {name}")
        verified[name] = digest
    return verified


def _analysis_inputs(root, seed, trajectory, contract, verified):
    from .gromacs_interface import bind_groups
    from .gromacs_request_plan import _SAFE_BASENAME_RE

    # The fourth EM input is the original coordinate topology, not the final GRO.
    prefix = f"r{seed}_"
    stamp = prefix + "em.sha256"
    rows = _text(root, stamp).splitlines()
    gro = rows[3].partition("  ")[2] if len(rows) == 5 else ""
    if not _SAFE_BASENAME_RE.fullmatch(gro) or ".." in gro or not gro.endswith(".gro"):
        raise ValueError("missing or unsafe original GRO in EM input receipt")
    verified.update(_verify(root, stamp, [gro]))
    nvt = prefix + "nvt.mdp"
    verified.update(_verify(root, prefix + "nvt.sha256", [nvt]))
    deck = _text(root, nvt)
    if hashlib.sha256(deck.encode()).hexdigest() != verified[nvt] or not deck.endswith(
        f"\ngen-seed = {seed}\n"
    ):
        raise ValueError("NVT input seed mismatch")
    inputs = bind_groups(
        dict(contract, topology=gro),
        [dict(seed=seed, paths=[trajectory])],
        verified,
        verified[gro],
        verified[prefix + "production.mdp"],
    )
    return dict(inputs, project_root=str(root))


def _msd_options(root, prod, mdp, inputs, verified):
    """Offer TOP-based choices; never interpret the GRO atom names as elements or masses."""
    from .openmm_msd import MolecularMSD
    from .solution import _inspect_topology

    gro, top = inputs["topology"], prod + ".processed.top"
    if (
        mdp.get("pbc", "xyz") != "xyz"
        or mdp.get("free-energy", "no") != "no"
        or float(mdp.get("mass-repartition-factor", 1)) != 1
    ):
        raise ValueError("check production PBC and actual masses against TPR")
    # Keep optional directory hints bounded. Never follow TOP preprocessor directives.
    _text(root, gro)
    if any(line.lstrip().startswith("#") for line in _text(root, top).splitlines()):
        raise ValueError("expected a self-contained processed topology")
    info, prepared = _inspect_topology(str(root / gro), str(root / top), processed_only=True)
    if info["coordinate_sha256"] != verified[gro] or info["topology_sha256"] != verified[top]:
        raise ValueError("GRO or processed TOP changed during MSD selection")
    groups = []
    for name, count in info["molecule_counts"].items():
        rows = [b for b in info["atom_blocks"] if b["name"] == name]
        blocks = MolecularMSD.resolved_templates(prepared, rows)
        if any("virtual_sites_local" in b for b in blocks):
            raise ValueError("verify virtual sites before choosing MSD tracers")
        sites = []
        for slot, atom in enumerate(prepared[1]._moleculeTypes[name].atoms):
            ids = [
                i + slot
                for row in rows
                for i in range(row["start_index"], row["stop_exclusive"], row["atoms_per_molecule"])
            ]
            sites.append(
                dict(
                    name=atom[4],
                    atom_type=atom[1],
                    local_index=slot,
                    options=dict(msd_directional=dict(mobile_atoms=ids)),
                )
            )
        groups.append(dict(name=name, count=count, com=dict(molecule_blocks=blocks), sites=sites))
    first = inputs["step_clock"]["first_step"]
    frames = 1 + (inputs["expected_last_step"] - first) // inputs["step_interval"]
    if frames < 2:
        raise ValueError("fewer than two scheduled coordinate frames")
    width = min(max(2, frames // 2), 65, 16384 // max(info["molecule_counts"].values()))
    return dict(
        processed_top=top,
        processed_top_sha256=verified[top],
        groups=groups,
        sampling=dict(
            detail="msd",
            discard_ps=0,
            stride=1,
            block_frames=width,
            msd_block_max_lag_frames=width - 1,
        ),
        scope="Preview only. Merge interface_inputs + sampling + ONE group.com or site.options. "
        "TOP masses and connectivity via OpenMM, not TPR decoding. Atom labels are not elements. "
        "Scheduled half-length blocks (minimum 2 frames, capped by lag and site limits); "
        "check actual frames, complete blocks, drift and diffusive regime. No fitting or independence assumed.",
    )


def _replica(root, names, seed):
    prefix = f"r{seed}_"
    prod, npt = prefix + "production", prefix + "npt"
    data = dict(
        seed=seed, state="inconsistent_records", start_evidence=[], checkpoint_present=False
    )
    prepared = {
        prod + ext for ext in (".tpr", ".mdp", ".processed.top", ".processed.mdp", ".sha256")
    }
    artifacts = {n for n in names if n.startswith((prod + ".", prod + "_", "#" + prod + "."))}
    if artifacts - prepared:
        data["start_evidence"].append("production_artifacts_or_launch_claim")
    try:
        checkpoint = root / (prod + ".cpt")
        data["checkpoint_present"] = (
            not checkpoint.is_symlink() and checkpoint.is_file() and checkpoint.stat().st_size > 0
        )
        stages = _text(root, prefix + "stages.log").splitlines()
        data["last_stage_record"] = stages[-1][:120]
        if any(s.startswith("production:") for s in stages):
            data["start_evidence"].append("production_stage_record")
        if data["start_evidence"] and not data["checkpoint_present"]:
            data["state"] = "launch_evidence_missing_checkpoint"
        if "npt:checks_passed" not in stages:
            data["state"] = "npt_completion_not_recorded"
            return data
        _verify(
            root,
            npt + ".handoff.sha256",
            [npt + suffix for suffix in (".sha256", ".gro", ".log", ".restart.sha256")],
        )
        _verify(
            root,
            npt + ".restart.sha256",
            [npt + suffix for suffix in (".cpt", ".log", ".tpr", ".edr")],
        )
        data["npt_handoff_verified"] = True
        if not data["start_evidence"] and stages[-1] != "npt:checks_passed":
            raise ValueError("unexpected stage records after NPT")
        if not artifacts and not data["start_evidence"]:
            data["state"] = "npt_handoff_only"
            return data
        verified = _verify(
            root,
            prod + ".sha256",
            [
                prod + ".tpr",
                prod + ".mdp",
                npt + ".gro",
                prod + ".processed.top",
            ],
        )
        deck = _text(root, prod + ".mdp")
        if hashlib.sha256(deck.encode()).hexdigest() != verified[prod + ".mdp"]:
            raise ValueError("production MDP changed during inspection")
        mdp = _settings("production", deck)
        start = int(mdp.get("init-step", 0))
        end = start + int(mdp["nsteps"])
        target_ps = float(mdp.get("tinit", 0)) + end * float(mdp["dt"])
        if not math.isfinite(target_ps):
            raise ValueError("invalid production clock")
        suffix, _, contract = _trajectory(
            mdp, dict(start_step=start, end_step=end, dt_ps=float(mdp["dt"]))
        )
        data.update(
            target_step=end,
            target_time_ps=target_ps,
            expected_last_frame_step=contract["expected_last_step"],
        )
        if not data["start_evidence"]:
            data["state"] = "production_inputs_present"
            return data
        if prod + ".log" in names:
            with _file(root, prod + ".log").open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 262144))
                tail = stream.read(262144)
            matches = re.findall(rb"(?m)^\s*Step\s+Time\s*\n\s*(\d+)\s+([0-9.eE+-]+)\s*$", tail)
            if matches:
                step, time = matches[-1]
                if math.isfinite(float(time)):
                    data.update(observed_step=int(step), observed_time_ps=float(time))
        if not data["checkpoint_present"]:
            return data
        if prod + ".restart.sha256" not in names:
            data["state"] = "checkpoint_unverified"
            return data
        restart = _verify(
            root,
            prod + ".restart.sha256",
            [prod + suffix for suffix in (".cpt", ".log", ".tpr", ".edr")],
        )
        if restart[prod + ".tpr"] != verified[prod + ".tpr"]:
            raise ValueError("production TPR changed during inspection")
        data["restart_receipt_verified"] = True
        data["checkpoint_sha256"] = restart[prod + ".cpt"]
        if "observed_step" not in data:
            raise ValueError("no readable step/time in production log tail")
        step = data["observed_step"]
        expected_ps = float(mdp.get("tinit", 0)) + step * float(mdp["dt"])
        if not start <= step <= end or abs(data["observed_time_ps"] - expected_ps) > 1e-5:
            raise ValueError("production clock mismatch")
        if step < end:
            if "production:checks_passed" in stages or prod + ".trajectory.sha256" in names:
                raise ValueError("completion markers conflict with production log")
            data["state"] = "production_checkpoint_before_target"
        elif (
            stages[-1] != "production:checks_passed"
            or "production:running" not in stages
            or prod + ".trajectory.sha256" not in names
            or b"Finished mdrun" not in tail
        ):
            data["state"] = "target_logged_incomplete_receipts"
        else:
            trajectory = prod + "." + suffix
            verified.update(_verify(root, prod + ".trajectory.sha256", [trajectory, prod + ".gro"]))
            data.update(state="production_complete", trajectory_file=trajectory)
            try:
                data["interface_inputs"] = _analysis_inputs(
                    root, seed, trajectory, contract, verified
                )
                data["interface_file_sha256"] = verified
                try:
                    data["msd_options"] = _msd_options(
                        root, prod, mdp, data["interface_inputs"], verified
                    )
                except Exception as exc:
                    # Optional parser or unsupported force field must not hide the trajectory.
                    data["msd_diagnostic"] = str(exc)[:256]
            except (OSError, ValueError) as exc:
                data["interface_diagnostic"] = str(exc)
    except (OSError, ValueError, OverflowError) as exc:
        data["diagnostic"] = str(exc)
    return data


def _extension(replica, extra):
    """Project the original output grid beyond the logged endpoint, never beyond a pause."""
    plan = dict(
        additional_steps=extra,
        status="unavailable",
        execution_supported=False,
        scope="resume=production only continues to the original TPR target. No extension "
        "execution here. Check job history, original TPR and decoded CPT step/time first.",
    )
    if replica["state"] == "production_checkpoint_before_target":
        return dict(plan, reason="Interrupted: verify checkpoint and finish original target first.")
    if replica["state"] != "production_complete" or "interface_inputs" not in replica:
        return dict(
            plan,
            reason="Check original CPT, TPR, completion and trajectory receipts; "
            "an MDP or last frame cannot establish restart state.",
        )
    inputs = replica["interface_inputs"]
    interval = inputs["step_interval"]
    clock = inputs["step_clock"]
    dt, origin = clock["dt_ps"], clock["origin_ps"]
    end = replica["observed_step"]
    target = end + extra
    try:
        duration = extra * dt
        target_ps = origin + target * dt
    except OverflowError:
        return dict(plan, reason="Extension clock overflow")
    if not math.isfinite(target_ps) or target_ps <= replica["target_time_ps"]:
        return dict(plan, reason="Extension time not representable")
    last = replica["expected_last_frame_step"]
    count = (target - last) // interval
    return dict(
        plan,
        status="schedule_only",
        logged_end_step=end,
        logged_end_time_ps=replica["observed_time_ps"],
        additional_time_ps=duration,
        projected_target_step=target,
        projected_target_time_ps=target_ps,
        previous_scheduled_frame_step=last,
        previous_scheduled_frame_time_ps=origin + last * dt,
        first_new_frame_step=last + interval if count else None,
        last_new_frame_step=last + count * interval if count else None,
        first_new_frame_time_ps=origin + (last + interval) * dt if count else None,
        last_new_frame_time_ps=origin + (last + count * interval) * dt if count else None,
        new_frame_count=count,
        continuity="Assumes unchanged output grid. Validate actual steps and times. Count only "
        "new steps beyond the logged endpoint; verify matching overlap coordinates and boxes "
        "before deduplication. Treat the continuation as the same trajectory, not a replica.",
    )


def inspect_directory(directory, extend_production_steps=None):
    if extend_production_steps is not None and (
        type(extend_production_steps) is not int or extend_production_steps <= 0
    ):
        raise ValueError("extend_production_steps must be a positive integer")
    root = Path(directory).resolve(strict=True)
    if not root.is_dir() or not any(
        root.is_relative_to(Path(value).resolve())
        for key in ("CHEM_COMPUTE_EVIDENCE_ROOT", "CHEM_COMPUTE_PROJECT_ROOT")
        if (value := os.environ.get(key)) and Path(value).is_absolute()
    ):
        raise ValueError("use a directory inside the configured project or evidence root")
    names = set(os.listdir(root))
    seeds = sorted(
        {
            int(match[1])
            for name in names
            if (match := re.match(r"r([1-9][0-9]{0,9})_(?:stages\.log$|production[._])", name))
        }
    )
    if not seeds or len(seeds) > 64:
        raise ValueError("expected 1-64 GROMACS pipeline seeds with stage or production records")
    replicas = [_replica(root, names, seed) for seed in seeds]
    if extend_production_steps is not None:
        for replica in replicas:
            replica["extension_plan"] = _extension(replica, extend_production_steps)
    return dict(
        status="observed",
        execution_performed=False,
        scheduler_state="unknown",
        replicas=replicas,
        qualification_boundary=(
            "Local files only. Check scheduler and launch history; absent evidence never proves "
            "production was not started. Steps come from the log, not binary checkpoint decoding. "
            "Verify original inputs and full pipeline before recovery. No restart authorization, "
            "trajectory frame validation or equilibration assessment."
        ),
    )
