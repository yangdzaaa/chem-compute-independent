"""Executed by the selected engine's Python in an isolated build directory."""

import json
import sys
from importlib import import_module
from importlib.metadata import version
from math import fsum, isclose, isfinite
from pathlib import Path


def export_model(backend, request):
    import numpy as np

    types = import_module(f"{backend}.types")
    project = types.Project()
    project.set_meta(model_name="chem_lattice", model_dimension=1, author="Chem Compute", email="")
    for name in request["species"]:
        project.add_species(name=name)
    project.species_list.default_species = request["species"][0]
    project.layer_list.cell = np.eye(3)
    project.add_layer(name="sheet")
    coordinates = []
    for index, species in enumerate(request["initial"]):
        name = f"x{index:04d}"
        project.add_site(
            layer="sheet", name=name, pos=(index / len(request["initial"]), 0, 0),
            default_species=species,
        )
        coordinates.append(project.layer_list.generate_coord(f"{name}.(0,0,0).sheet"))
    for process in request["processes"]:
        conditions = [
            types.Condition(coord=coordinates[site], species=species)
            for site, species in process["conditions"]
        ]
        actions = [
            types.Action(coord=coordinates[site], species=species)
            for site, species in process["actions"]
        ]
        project.add_process(
            name=process["name"], rate_constant=repr(process["rate"]),
            condition_list=conditions, action_list=actions, enabled=True,
        )
    project.save("model.xml")
    return version("python-kmos" if backend == "kmos" else "kmcos")


def trajectory(model, request, budget):
    base = model.base
    processes = [int(getattr(model.proclist, row["name"])) for row in request["processes"]]
    if sorted(processes) != list(range(1, int(model.proclist.nr_of_proc) + 1)):
        raise ValueError("native_process_mapping_mismatch")
    for number, process in zip(processes, request["processes"], strict=True):
        if not abs(float(base.get_rate(number)) / process["rate"] - 1.0) <= 1e-12:
            raise ValueError("native_rate_readback_mismatch")
    species = {int(getattr(model.proclist, name)): name for name in request["species"]}
    species_numbers = {name: index for index, name in species.items()}

    def configuration():
        return [
            species[int(model.lattice.get_species([0, 0, 0, site]))]
            for site in range(1, len(request["initial"]) + 1)
        ]

    if configuration() != request["initial"]:
        raise ValueError("native_initial_state_readback_mismatch")
    counts = [0] * len(processes)
    events = []
    crossing = None
    last_time = 0.0
    reason = "event_budget"
    switch_times = request.get("switch_times_s", ())
    switches = []
    horizon = request["horizon"]

    def apply_condition(stage, state):
        active_rates = []
        for number, process in zip(processes, request["processes"], strict=True):
            rate = process["stage_rates"][stage]
            base.set_rate_const(number, rate)
            if float(base.get_rate(number)) != rate:
                raise ValueError("native_stage_rate_readback_mismatch")
            if rate:
                enabled = all(state[site] == name for site, name in process["conditions"])
                if int(base.get_nrofsites(number)) != int(enabled):
                    raise ValueError("native_stage_process_availability_mismatch")
                if enabled:
                    active_rates.append(rate)
        base.update_accum_rate()
        if not isclose(float(base.get_accum_rate(len(processes))), fsum(active_rates), rel_tol=1e-12):
            raise ValueError("native_stage_total_rate_readback_mismatch")

    def change_condition(boundary):
        base.set_kmc_time(boundary)
        if base.get_kmc_time() != boundary:
            raise ValueError("native_stage_clock_readback_mismatch")
        state = configuration()
        switches.append([boundary, state])
        apply_condition(len(switches), state)

    if switch_times:
        apply_condition(0, request["initial"])
    while True:
        boundary = switch_times[len(switches)] if len(switches) < len(switch_times) else None
        next_switch = boundary if boundary is not None and boundary <= horizon else None
        base.update_accum_rate()
        total = float(base.get_accum_rate(len(processes)))
        if not isfinite(total) or total < 0.0:
            raise ValueError("native_invalid_total_rate")
        if total == 0.0:
            if next_switch is not None:
                change_condition(next_switch)
                last_time = next_switch
                continue
            reason = "absorbed"
            break
        # Inspect one event beyond the budget to tell an actual budget stop from
        # a right-censored residence interval. Its state is verified separately.
        model.do_steps(1)
        time = float(base.get_kmc_time())
        if not isfinite(time) or time <= last_time:
            raise ValueError("native_clock_precision_exhausted")
        fired = [
            index for index, number in enumerate(processes)
            if base.get_procstat(number) != counts[index]
        ]
        if len(fired) != 1 or base.get_procstat(processes[fired[0]]) != counts[fired[0]] + 1:
            raise ValueError("native_event_counter_mismatch")
        index = fired[0]
        if next_switch is not None and time >= next_switch:
            # The engine's one-step API commits its lookahead. Restore exactly
            # the affected slots and choose afresh under the next condition.
            process = request["processes"][index]
            after = configuration()
            if any(after[site] != value for site, value in process["actions"]):
                raise ValueError("native_stage_lookahead_state_mismatch")
            for site, value in process["conditions"]:
                if after[site] != value:
                    model.put([0, 0, 0, site + 1], species_numbers[value])
            counts[index] += 1
            change_condition(next_switch)
            last_time = next_switch
            continue
        if time >= horizon or len(events) == budget:
            crossing = [time, index]
            if time >= horizon:
                reason = "horizon"
            break
        events.append([time, index])
        counts[index] += 1
        last_time = time
    result = {
        "events": events, "crossing": crossing, "reason": reason, "state": configuration(),
    }
    if switch_times:
        result["switches"] = switches
    return result


def execute_model(backend, request):
    sys.path.insert(0, str(Path.cwd()))
    model_class = import_module(f"{backend}.run").KMC_Model
    trajectories = []
    for seed, budget in zip(request["seeds"], request["budgets"], strict=True):
        with model_class(size=[1], banner=False, random_seed=seed) as model:
            trajectories.append(trajectory(model, request, budget))
    return trajectories


if __name__ == "__main__":
    stage, backend, request_path, result_path = sys.argv[1:]
    request = json.loads(Path(request_path).read_bytes())
    stage_function = {"export": export_model, "execute": execute_model}[stage]
    result = stage_function(backend, request)
    Path(result_path).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
