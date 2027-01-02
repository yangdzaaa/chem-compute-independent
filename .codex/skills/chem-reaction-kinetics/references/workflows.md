# Reaction kinetics workflows

## Check reaction evidence and task lineage

Discover each domain with `chem_compute_list_tools` at `detail=full`, then pass these envelopes to
`chem_compute_call_tool`. Inspect the inner `result.status` even if the handler ran successfully.
The following labels and file names are synthetic.

```json mcp=method_advisor_missing_evidence case=minimum-evidence
{"server":"method-advisor","tool":"method_advisor_missing_evidence",
 "arguments":{"required_refs":["geometry","frequencies"],"evidence_refs":["geometry"]}}
```

Expect `BLOCK` with `frequencies` missing. Add that reference after checking the source and expect
`PASS` for inventory completeness. Omitting the requirements gives `REVIEW`. The scientific gate
stays unknown. Check method, basis, charge, multiplicity and stationary point independently.

### 核查反应路径缺口：缺失的对照、参考态与势垒节点

```json mcp=reaction_profile_missing_nodes case=path-evidence
{"server":"reaction-profile","tool":"reaction_profile_missing_nodes","arguments":{
 "hypotheses":[{"name":"path","required_labels":["R","P","C"],"references":["ref"],
                "barriers":["TS"],"solvation":["S"],"controls":["C"]}],
 "reference_requirements":{"ref":{"method":"HF","energy_kind":"electronic","geometry_hash":"g",
                                  "charge":0,"multiplicity":1}},
 "nodes":[{"label":"R","verified":true,"evidence_ref":"R.log"},
          {"label":"P","verified":true,"evidence_ref":"P.log"},
          {"label":"ref","verified":true,"evidence_ref":"ref.log","method":"HF",
           "energy_kind":"electronic","geometry_hash":"g","charge":0,"multiplicity":1},
          {"label":"S","verified":true,"evidence_ref":"S.log"},
          {"label":"TS","verified":true,"evidence_ref":"TS.log"}]}}
```

Here C is both a required node and a control. Missing C gives `BLOCK`. Appending only
`{"label":"C"}` gives `REVIEW`. Complete it with
`"verified":true,"evidence_ref":"C.log"` to obtain `PASS` and `mechanism=not_evaluated`.
Check the final structure against the intended product, including dissociated products where
appropriate. Missing output, a failed connectivity check or an explicit `excluded_from_target`
flag on the node or its parsed record keeps that product out of the verified inventory.
An XYZ frame with `balanced=true` has matching atom counts. Its screen does not establish
reaction balance. Adding `"target_graph_eligible":false` to P in the example blocks P even
if C is present and P is marked verified. The same holds for a selected `identity_review`
or `species_screen` with unassessed balance. Preserve that screen as preparation history.
Use a separate final calculation record after checking the reference and selected frame
hashes, ordered atom mapping, electronic state, final connectivity and reaction balance.
A selected frame with missing atoms, changed connectivity or suspected proton transfer
cannot supply the original species' free energy. Restore the correct frame or assess
the new product under its own identity. An unselected earlier frame does not veto it.
Supply typed `reference_requirements` for quantitative comparisons, including integer charge,
positive integer multiplicity and temperature in K for G or H. Supply each thermal value as
`energy_hartree` with the same `temperature_k` and `energy_kind` on all nodes. Keep the
original SCF, counterpoise and ONIOM records separate from the thermal table. For plot data,
require unique labels, comparable finite energies in hartree and no rejected gate. A 0.01 Eh
increase gives 26.255 kJ/mol. Resolve blocked rows before exporting to a fresh path.

Give barriers, solvation and controls distinct evidence labels. Reusing one label
across those roles gives `REVIEW` and `ambiguous_evidence_roles`. A barrier
with explicit saddle mode evidence needs exactly one imaginary mode. A
reviewed barrier estimate need not derive from a TS log. When using a TS log,
keep the selected `parsed.optimization_completed` and
`parsed.imaginary_frequency_count` plus the corresponding `irc` result from
`irc_endpoints`. Check `barrier_issues` for incomplete optimization and
unmatched endpoints. One imaginary frequency alone cannot verify that the two
IRC directions reach the intended minima. Review the atom mapping, endpoint
structures and original log before deciding whether to recalculate. Check
`invalid_barrier_modes`, `identity_issues` and `unverified_evidence` before using
the inventory. To test shared reference withdrawal, repeat `path-evidence` with
the completed C node and a second hypothesis named alternative using the same
reference. Setting `acceptance_withdrawn=true` on ref must list it once as missing
and show both affected hypotheses. Recheck the source before supplying a valid replacement.

For competing pathways, inspect `distinct_node_priority` for missing states and
references, and `distinct_barrier_priority` for absent branch-specific barrier
records. `contrasting_pairs` counts differences in requirements, not kinetic
importance or the probability of a mechanism. Check `hypothesis_contrasts` for
shared prerequisites. Under each path's `review.barriers`, inspect
`supplied_for_review` before requesting anything in `not_supplied`. Check for
ambiguous labels and archived or running jobs first. If only solvent or control
evidence is missing, retain the gas-phase results. A missing barrier does not
establish which path is faster.

### Reference replacement and task lineage

```json mcp=chem_compute_campaign_evidence_matrix case=reference-replacement
{
  "tasks":[],
  "efficiency":{"closed":true,"reuse":[
    {"demand_id":"surface","source_system_id":"radical","result_id":"checked-frame",
     "eligible":true,"verified":true,"replaced":true},
    {"demand_id":"solution","source_system_id":"radical","result_id":"checked-frame",
     "eligible":true,"verified":true,"replaced":false},
    {"demand_id":"different-method","eligible":false}
  ]}
}
```

The example assumes the geometry, mapping, constraints, charge, multiplicity,
method and thermal state were checked independently. Read
`efficiency.verified_reuse.final_rate` (1/2). Each eligible demand counts once.
`reuse` also includes self-reports without result IDs. These cannot confirm a
replacement. Unresolved replacements give bounds, and zero eligible demands give
no rate. Supply the original `source_system_id` for shared references. It defaults
to the demand ID. Conflicting descriptions of one source appear under
`reuse_source_conflicts`. A withdrawn result cannot serve any demand bound to
that producer and result ID. No count here proves scientific qualification.

In `path-evidence`, a second hypothesis can list the same `ref`. Read
`reference_usage.ref.hypotheses` for the affected paths, `requirements_matched`
for the declared comparison and `verified` for the inventory check. These do
not count avoided calculations. Count reuse only when a checked artifact
actually replaced a new calculation, relative to eligible requests.
Use the same `reference_requirements` in the energy table, Gaussian gate
readback and plot request. A different `parsed.geometry_hash` or
`energy_source.method` blocks a vertical comparison even if the outer label
matches. Check atom order and constraint masks when supplied. Resolve conflicts
from the original frame before replay. A dissociated product needs a separate
identity confirmation (`identity_valid=true`), with evidence specific to that
product. Set `intact_target=true` on a node requiring an intact adsorbate. For
example, a confirmed O* + H* endpoint cannot fill OH* at another site. Keep the
original observation and its `dissociated=true` flag; review O* + H* under its
own label, not by clearing a failed OH* gate. Check barriers, solvation and
experimental controls independently.

A converged preoptimization seed is a lead, not independent DFT evidence.
Keep its original screening warnings or `role=preoptimization_seed_only`
on the selected source. Review `identity_issues` and the affected branch's
missing states, references and barriers. Keep a subsequently evaluated DFT
endpoint separate, with the seed only in `attempts`. Use matching methods
and fidelity for relative energies; absent metadata cannot prove equivalence.

For Gaussian or ORCA refinement use `visualization_molecular_analysis`:
`output_summaries` with `include_thermal_sources=true`, then
`reaction_free_energies` with the selected optimization, frequency and
single-point records and explicit `single_point_model`. Check pinned hashes,
atom mapping and `single_point_rmsd_angstrom`; matching formulas or titles
alone do not bind a geometry. For a single-conformer G table carry the
**used** conformer record as `energy_source`, its corrected `g_hartree` as
`energy_hartree`, and the common thermal method, temperature and standard
state on each node. Keep the refinement method, basis and environment in
`single_point`. A blocked conformer may retain an uncorrected G: do not
extract that number as a substitute. Use the original molecular reaction
report for ensembles or to recheck changed source files.

For competing saddles, pass each native conformer as its barrier node's
`energy_source`. Retain signed frequencies, mode records, status, reason,
and IRC evidence. `explicit_single_point_source_required:TS-B[0]` in the
kinetics caveat identifies the species and zero-based conformer lacking
the requested single-point source. Check for an existing compatible
output first. This is not an absent TS, a request to repeat frequencies,
or proof that later IRC checks will pass. In a batch, select a complete
case by `case_id` to inspect it independently, not as a rate comparison
against the incomplete path.

A native CP2K frame's `scf=converged` covers only its electronic calculation.
Do not use a step-limited or intermediate geometry as a relaxed state, even
if the segment later converged. Keep the numbered final frame, including
`native_step`, `source_calculation_mode`, `source_optimization_termination`
and `cp2k_optimization_frame`. For a refined single point, put the converged
optimization frame under `energy_source.selected_frame` and bind its
`geometry_hash` to the single point's independently checked matching hash on
`energy_source`. A single point alone can still be tabulated as electronic
energy without claiming an endpoint or filling a required pathway state.
Convergence alone does not establish a minimum or verify a saddle.

```json mcp=qc_workflow_manifest_create case=opt-before-freq
{"server":"qc-workflow","tool":"qc_workflow_manifest_create","arguments":{
 "manifest_path":"qc.json","tasks":[{"task_id":"opt","workdir":"opt","status":"completed"},
 {"task_id":"freq","workdir":"freq","parents":["opt"]}]}}
```

Replace the path with an unused absolute path inside the project. Empty templates yield no tasks.
Use nonblank status strings and object metadata when supplied. Validate the same manifest with
`qc_workflow_manifest_validate`, then call `qc_workflow_next_batch` with a positive batch size.
Only freq is eligible. `qc_workflow_lineage_export` to a new output path should show opt → freq.
Resolve missing parents, duplicate IDs and cycles at the source. Check actual optimization
convergence before running frequencies. For cost replay, keep target, task and job identity
consistent across attempts and segments. Reconcile conflicting records before summing core-hours.

When replaying `molecular.reaction.v1`, recover the original conformer inventory, segment hashes,
observed pressure and temperature, integer charge/spin and both IRC endpoints. Regenerate a failed
report from the source logs. For a unimolecular step compare each rate in s⁻¹ with
`(kBT/h) exp(−1000 ΔG‡/(RT))` for ΔG‡ in kJ/mol before adding isotope or tunnelling corrections.

Use a common energy kind, method and reference state for each molecular energy table.
Supply thermal values in Hartree at the same positive temperature. An explicit failed
SCF or optimization invalidates that node even if a finite energy was printed.
Resolve a unit or reference conflict from the original calculation before retrying.

```json mcp=reaction_profile_energy_table case=matched-thermal-table
{"server":"reaction-profile","tool":"reaction_profile_energy_table","arguments":{
 "required_labels":["A","B"],"nodes":[
  {"label":"A","energy_kind":"G","temperature_k":300,"energy_unit":"hartree","energy_hartree":-2.0,"method":"fixture","reference_state":"1bar","scf_converged":true},
  {"label":"B","energy_kind":"G","temperature_k":300,"energy_unit":"hartree","energy_hartree":-1.99,"method":"fixture","reference_state":"1bar","scf_converged":true}
 ]}}
```

Expect about 26.255 kJ/mol for B relative to A. This difference gives no activation barrier.
An optional `energy_source` object describes the selected quantity. For B its G,
method and temperature must match the declared −1.99 Eh, fixture and 300 K.
Keep the underlying SCF value separately in `parsed.last_scf_energy_hartree`.
For a recovery check add `"parsed":{"status":"pending"}` to B. The inner result should
return `BLOCK` and an empty table. An explicit failure in a parsed source, SCF assessment,
conformer or ensemble also invalidates rates that depend on it. Recheck the original output
and recover the matching calculation before retrying. Keep independently completed cases
separate from ongoing work. A partial molecular cycle collection needs an explicit, complete
case with a verified closure. An intended dissociation product still needs its own identity check.
Check each matched IRC endpoint against the conformer from the same file and segment.
The molecular reader's numeric `electronic` value is in Hartree. A cancelled G or S
record cannot support a thermal comparison even when G = H − TS closes numerically.
For ONIOM, counterpoise and correlated single points, inspect the selected
`family_evidence` or `printed_electronic` record. A failed record leaves a required
node missing. Recover the selected energy before comparing nodes, even if the SCF
energy is readable.

For electrode reactions, use [the CHE pathway example](../../chem-electrocatalysis/SKILL.md)
to resolve each signed step and its potential limits. Supply an independent barrier in the same
reference state before constructing a kinetic step. Check the reverse barrier against the signed
reaction energy. Keep missing channels separate from zero measured production.

## Inspect the cost of a kinetic input

Call `chem_compute_campaign_evidence_matrix` directly on supplied receipts. This synthetic
path calculation has an elapsed time of 1800 s and only one measured segment.

```json mcp=chem_compute_campaign_evidence_matrix case=kinetic-cost-focus
{
  "tasks": [{
    "system_id":"hop", "attempt":1, "engine":"vasp", "job_id":"12",
    "remote_workdir":"/offline-archive/hop", "preview":false,
    "scheduler_receipt":{
      "JobId":"12", "WorkDir":"/offline-archive/hop", "SLUID":"hop-1",
      "JobState":"COMPLETED", "ElapsedRaw":1800,
      "allocation_segments_complete":false,
      "allocation_segments":[
        {"segment_id":"first","start_s":0,"end_s":900,"AllocCPUS":4,"AllocTRES":"gres/gpu=2"}
      ]
    }
  }],
  "efficiency":{"closed":true,"focus_system_ids":["hop","control"]}
}
```

In `efficiency.focused_attempts.hop`, expect `cost_status=partial` and
`cost_bounds.dft_core_hours=[1,null]`. The missing control has `missing_receipts`.
For this exercise add a second segment from 900 to 1800 s with eight CPUs and one GPU,
then mark the segments complete. Expect bounds of [3,3] core hours and [0.75,0.75] GPU hours.
An open allocation or missing attempt leaves the upper bound unknown even when some costs
are observed. Keep the original job ID, work directory and allocation identity across snapshots.
Resolve conflicting aliases from the source. Use boolean `preview` and unique nonblank focus IDs.
Accounting alone cannot qualify a pathway.

## Closed single-site isomerization from a project receipt

Pass the full `chem_compute_project_free_energy` result to `chem_compute_campaign_plan_followups` in
`task.handoff.free_energy` with `task_family=microkinetics` and a passing source gate. Keep the original
trajectory endpoints, signed references, net formula and state checks for every minimum and saddle.
For example, use `steps=[{"reactant":"A","product":"B","ts":"TS","verified_endpoints":["A","B"],"connectivity_evidence":"irc.log"}]`,
`initial={"A":1,"B":0}` and `time_s=1` for an A to B transient only when the named path was verified.
The solver rechecks the bond pairs and elemental balance on replay. If a saved summary lacks those
inputs or conflicts with the source, recover the original rows and regenerate the receipt.
The transient alone does not establish steady state or turnover frequency.

## Run and resume spatial kMC through MCP

Keep the original checkpoint, model, seeds and absolute sampling clock together. An event at a
block boundary belongs to the next block. In a window with just the last event, its tracked first
hit must equal the event time. On `lattice_checkpoint_last_event_missing` or
`lattice_checkpoint_first_hit_mismatch`, recover an intact checkpoint or replay from the original
seeds. Compare the windows and cumulative counts. `events_this_call` counts only the current segment.

Use unique names after trimming leading and trailing whitespace across populations, species, stoichiometry, state energies and transfer coefficients. On `duplicate_normalized_kinetic_key`, resolve the collision in the source. Check every positive site pool against its initial populations. For an underflowed activity, check the pressure or solution units and standard state before solving again.

Check both rows and columns of the lateral interaction and lattice grand-energy matrices. Each site may have only one initial override. For `steady_review.initials`, compare physically distinct populations, including the original `initial`. Renaming a species by padding it with spaces cannot supply a second starting state.

For `model="open"`, read `integrated_balance_error.elements_per_site` and `charge_e_per_site` for the numerical difference between the final and initial surface inventory plus signed reservoir yields. A staged prediction reports each segment and the whole protocol. Inspect the film inventory separately when exchange with a bulk phase is present. A small residual checks conservation within the supplied model. It cannot establish chemical identity.

For supplied spatial rates, include `document.chemistry` with the surface and reservoir formulas, signed charges and source to obtain a chemical balance check. Empty formulas can represent empty sites and electron reservoirs. A neutral reservoir needs an elemental composition, and explicit element counts must be positive. Correct `invalid_formula` at the source. If the compositions are unknown, omit chemistry and report `chemical_balance.status="unchecked"`.

Discover `chem_compute_campaign_plan_followups` on `compute`. Call it directly with `{"task":{"task_family":"microkinetics","schema":"lattice_kmc"}}` for the current model and option definitions. The example below uses synthetic reversible adsorption on four independent sites. Its gate applies only to this fixture. Use the actual upstream gate and sourced rates for research.

The returned schema includes `backend_capabilities` with local installation and version evidence. `adapter="finite_cell"` identifies the opt-in kmos and kmcos cross-check. Read `installation_evidence`, `runtime_status` and `license_evidence` independently. Zacros and KMCLib have `adapter="probe_only"`. Zacros discovery checks for a launcher without starting it and leaves local entitlement `unknown`. Use Zacros through its publisher's licensed distribution. The KMCLib probe reports the upstream GPLv3 license and an installed distribution's license expression when its metadata provides one. `backend_probe=true` adds the capability snapshot to a run. Every run emits `input_receipt` with the document, options, network, source and evidence-kind digests. Preserve this receipt when handing MKM, DFT or MLP rates into a spatial run. [Zacros distribution](https://zacros.org/software/obtain-zacros) · [KMCLib license](https://github.com/leetmaa/KMCLib#license-and-copying)

For a normal in-tree run with capability evidence, add `backend_probe: true` to the existing `options` object. The receipt is returned for every run, including compact and partial responses.

```json mcp=chem_compute_campaign_plan_followups case=spatial_adsorption
{
  "task": {
    "task_id": "adsorption", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "lattice_kmc",
      "document": {
        "lattice": {"mode":"periodic","source":"synthetic chain","shape":[4],"periodic":[true],"bonds":[],
                    "basis":[{"id":"a","site_type":"A","initial":"*"}]},
        "site_types": {"A":["*","C"]},
        "rules": [{"id":"adsorb","roles":[{"site_type":"A","before":"*","after":"C"}],
                   "rate":{"mode":"supplied","forward_s_inv":2.0,"reverse_s_inv":1.0,"unit":"s^-1",
                           "source":"test","evidence_kind":"synthetic","reservoir_change":{"C(g)":-1}}}],
        "seeds": [1,3], "equilibration_s": 0.0, "end_time_s": 5.0,
        "production_blocks": 4, "track_exposure": ["adsorb"]
      },
      "options": {"event_budget":1}
    }
  }
}
```

Expect `partial` after one event per replica. Withhold dependent predictions. Copy `required_followups[0].checkpoint` into `task.handoff.checkpoint`, keep the document and seeds unchanged and use `options.event_budget=1000` for the next call on this fixture. On `BLOCK`, inspect `caveats` and recover the matching document and checkpoint. Incompatible versions require a fresh run from the original inputs within the authorized budget. Never edit a digest or version to resume.

After `ok`, check `windows.production.event_exposure`. The example observes adsorption in both replicas after continuation. For a tracked rule, `window_event_probability` estimates the probability of at least one forward or reverse event during the same physical window under the declared initialization. The 95% Clopper–Pearson interval uses independent replicas, including replicas with zero events. With positive exposure and zero hits, report the upper bound. When all replicas have zero exposure, the interval is withheld and the row reports `no_exposure`. The probability interval applies to the window and its preparation. Use `mean_integrated_propensity_events_per_replica` to inspect kinetic exposure and `absorbed_at_window_start_count` to identify replicas already in an absorbing state. Scientific qualification remains `not_evaluated`.

For a bounded local cross-check set `options.backend` to `kmos` or `kmcos` and start a fresh run. When adapting `spatial_adsorption`, omit `document.track_exposure` from the native input. Event exposure needs the internal solver. Keeping this option produces `lattice_native_unsupported_analysis_use_internal`. Preserve the original internal run and use each backend's own checkpoint.

Set `CHEM_COMPUTE_EVIDENCE_ROOT` to an existing absolute directory outside the checkout before starting MCP. The adapter exports the compiled sites and directional events into one finite cell and uses the engine's `local_smart` Fortran clock and sampler. Occupancy-dependent rates expand into separate guarded processes. For a `potential_protocol`, the native adapter updates each process rate at the declared absolute switch time, verifies the engine clock and occupancy at the switch, and exposes `replicas[].stage_switches`. The native clock, event counters and final occupations are read back and checked. The analytical comparison still needs an independent topology and rate check because the adapters share Chem Compute's event compiler. Limits are 16 sites, 32 states, 256 native processes, 8 replicas, and a cumulative budget of 20,000 events per replica. See the [kmos documentation](https://kmos.readthedocs.io/) and [kmcos documentation](https://kmcos.readthedocs.io/).

```json mcp=chem_compute_campaign_plan_followups case=spatial_native
{
  "task": {
    "task_id": "native-reversible-pair", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "lattice_kmc",
      "document": {
        "lattice": {"mode":"periodic","source":"synthetic alternating two-cell ring","shape":[2],"periodic":[true],
          "basis":[{"id":"a","site_type":"top","initial":"*"},{"id":"b","site_type":"bridge","initial":"*"}],
          "bonds":[{"basis":["a","b"],"offset":[1],"directed":true}]},
        "site_types":{"top":["*","C"],"bridge":["*","C"]},
        "rules":[
          {"id":"ads_top","roles":[{"site_type":"top","before":"*","after":"C"}],
           "rate":{"mode":"supplied","forward_s_inv":2,"reverse_s_inv":1,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic","reservoir_change":{"C(g)":-1}},
           "local_balance":{"delta_omega_ev":-0.017919240763804,"source":"analytic"}},
          {"id":"ads_bridge","roles":[{"site_type":"bridge","before":"*","after":"C"}],
           "rate":{"mode":"supplied","forward_s_inv":1,"reverse_s_inv":1,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic","reservoir_change":{"C(g)":-1}},
           "local_balance":{"delta_omega_ev":0,"source":"analytic"}},
          {"id":"hop","orientation":"along","edge_kind":"nearest",
           "roles":[{"site_type":"top","before":"C","after":"*"},{"site_type":"bridge","before":"*","after":"C"}],
           "rate":{"mode":"supplied","forward_s_inv":0.9,"reverse_s_inv":1.8,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic"},
           "local_balance":{"delta_omega_ev":0.017919240763804,"source":"analytic"}}
        ],
        "thermodynamics":{"temperature_k":300,"reference_state":"synthetic","source":"analytic",
          "pair_energies":[{"edge_kind":"nearest","endpoints":[{"site_type":"top","state":"C"},{"site_type":"bridge","state":"C"}],"energy_ev":0.025851999786436}],
          "equilibrium_state_grand_energies_ev":{"top":{"*":0,"C":-0.017919240763804},"bridge":{"*":0,"C":0}}},
        "chemistry":{"source":"synthetic carbon inventory","surface":{"*":{"formula":"","charge":0},"C":{"formula":"C","charge":0}},"reservoirs":{"C(g)":{"formula":"C","charge":0}}},
        "seeds":[17,39,61,83],"equilibration_s":20,"end_time_s":200,"production_blocks":4
      },
      "options":{"backend":"kmos","event_budget":6000,"stop_time_s":0.2,"include_checkpoint":true,
        "diagnostics":{"competition":{"origin":"window","channels":{"adsorption":{"rule_id":"ads_top","direction":"forward"},"diffusion":{"rule_id":"hop","direction":"forward"}}}}}
    }
  }
}
```

Expect a partial native receipt. Remove `stop_time_s` and copy `required_followups[0].checkpoint` into `task.handoff.checkpoint` with the same backend, version, document and seeds. A fresh MCP process rebuilds the model and verifies the replayed event prefix. In the current process, `native_receipt.build_reused` identifies a reused compiled model. The saved event count plus the next budget must fit the cumulative limit. On `BLOCK`, inspect `caveats` and recover the original checkpoint and conditions, or rerun from the declared initial state.

After `ok`, inspect `windows.production.competition.channels[].cumulative_incidence` for the first configured directional event among independent replicas through the same physical horizon. Read `outcomes` for prior hits, absorption and censoring. A partial window withholds incidence. Check `chemical_balance.status` against the declared surface and reservoir compositions. In this fixture, each forward adsorption adds one surface C and consumes one gas-phase C, desorption reverses that exchange, and diffusion preserves both counts. Reconstruct inventories from accepted events when checking an individual trajectory. Compare equilibrated coverage and forward/reverse fluxes with an independent finite-state calculation. Scientific qualification remains `not_evaluated`.

For finite feed or product inventories, add `document.inventory` with `initial_amount`, optional `capacity`, nonnegative `refill_rate_per_s`, and an evidence `source` for each reservoir named by a rule's signed `reservoir_change`. Internal kMC multiplies a consuming direction's propensity by the available amount, disables it at zero, integrates linear refill in physical seconds, and applies production in the reverse direction. Replica detail returns `inventory`, `inventory_events`, and `inventory_event_count`. The checkpoint stores the same inventory state and event prefix. Compare depletion, refill, reverse production, competition and resumed output against the direct run. A zero-feed absorbing segment is distinct from a partial window with no exposure. The kmos/kmcos finite-cell adapters block inventory feedback with `lattice_native_inventory_feedback_requires_internal_backend` because their generated process rates cannot express arbitrary per-trajectory reservoir state without a backend-specific callback. Zacros and KMCLib remain probe-only in this package.

```json mcp=chem_compute_campaign_plan_followups case=spatial_inventory
{
  "task":{"task_id":"finite-feed","task_family":"microkinetics","gate_status":"PASS","handoff":{
    "model":"lattice_kmc",
    "document":{
      "lattice":{"mode":"explicit","source":"synthetic finite-feed site","sites":[{"id":"a","site_type":"A","initial":"*"}]},
      "site_types":{"A":["*","C"]},
      "rules":[
        {"id":"adsorb","pathway":"feed","roles":[{"site_type":"A","before":"*","after":"C"}],
         "rate":{"mode":"supplied","forward_s_inv":8,"reverse_s_inv":0,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic","reservoir_change":{"C(g)":-1}}},
        {"id":"desorb","pathway":"product","roles":[{"site_type":"A","before":"C","after":"*"}],
         "rate":{"mode":"supplied","forward_s_inv":2,"reverse_s_inv":0,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic","reservoir_change":{"C(g)":1}}}
      ],
      "inventory":{"C(g)":{"initial_amount":1,"capacity":2,"refill_rate_per_s":0.5,"source":"synthetic feed controller"}},
      "seeds":[1,3,7,9],"equilibration_s":0,"end_time_s":4
    },
    "options":{"event_budget":1,"detail":"replicas","include_checkpoint":true}
  }}
}
```

Call this example with the internal backend. After the partial response, copy its checkpoint into the handoff and raise the event budget. Verify each event's `before` and `after` inventory, nonnegative depletion, refill between events, and equality of direct and resumed checkpoints. Add `backend="kmos"` or `backend="kmcos"` only to receive the explicit unsupported-feedback blocker.

On `invalid_lattice_checkpoint_inventory_event`, recover the original checkpoint with the same model and seeds or restart from its initial state. The retained events must agree with the rule, sites, direction, signed reservoir exchange and counts. The cumulative block counts must also leave a feasible population at each block boundary. Recomputing a digest cannot repair inconsistent physical records.

For rates at a fixed potential, use `document.network.potential_response` with the unshifted reference MKM, matched surface-state and transition-state grand energies in eV, the potential scale, and evidence per grid point. The same interpolation as the open MKM yields both directional standard-state rates. Spatial mapping then applies activities and the assignment factor once. If you declare `local_balance`, supply the grand-energy change at the **run** potential and reservoir activities. Pair-energy parameters still need their own evidence at those conditions. A target outside the supplied bracket, a reference mismatch or a request for verified constant-potential evidence blocks the run.

**Fixture:** 电位插值：固定电位下的合成格点动力学，未验证恒电位势垒。

```json mcp=chem_compute_campaign_plan_followups case=spatial_fixed_potential
{
  "task":{"task_id":"potential-check","task_family":"microkinetics","gate_status":"PASS","handoff":{
    "model":"lattice_kmc",
    "document":{
      "lattice":{"mode":"periodic","source":"synthetic independent sites","shape":[4],"periodic":[true],"basis":[{"id":"a","site_type":"A","initial":"*"}]},
      "site_types":{"A":["*","C"]},
      "rules":[{"id":"adsorb","roles":[{"site_type":"A","before":"*","after":"C"}],
        "rate":{"mode":"open_network","ts":"ads","factor_per_assignment":1,"mapping_source":"one independent site"}}],
      "network":{"source":"synthetic reference MKM","evidence_kind":"synthetic","site_type_pools":{"A":"A"},
        "document":{"model":"open","pools":{"A":1},"initial":{"*":1,"C":0},"time_s":12,"residual_tolerance_s_inv":0.000001,
          "species":{
            "*":{"formula":"","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
            "C":{"formula":"C","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
            "C(g)":{"formula":"C","charge":0,"sites":{},"g_ev":0,"activity":0.35,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"}},
          "steps":[{"ts":"ads","reactants":{"C(g)":1,"*":1},"products":{"C":1},"forward_barrier_ev":0.76,"imaginary_modes":1,"connectivity_evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"}]},
        "potential_response":{"model":"linear_grand_free_energy_interpolation","potential_scale":"synthetic scale","potential_v":0.1,"reference_potential_v":0,
          "temperature_k":300,"method_profile":"analytic","reference_state":"1bar","points":[
            {"potential_v":0,"surface_ev":{"*":0,"C":0},"transition_ev":{"ads":0.76},"evidence":"synthetic reference"},
            {"potential_v":0.2,"surface_ev":{"*":0,"C":-0.06},"transition_ev":{"ads":0.72},"evidence":"synthetic shifted"}]}},
      "seeds":[1,3],"equilibration_s":2,"end_time_s":12
    },
    "options":{"event_budget":1000,"include_checkpoint":true}
  }}
}
```

Inspect `rates[].provenance.potential_response` for the bracket and evaluated network digest, and `input_receipt.potential_energy_point_sources` for the grid sources. This fixture interpolates forward and reverse barriers to 0.74 and 0.77 eV before the forward adsorption activity of 0.35 is applied. If the grid changes, start from fresh initialization and keep the earlier checkpoint with its original input.

For an independent check, pass the nested `network.document` as the open handoff with the same `potential_response` at 0, 0.1 and 0.2 V. At 0.1 V the spatial rates are a = 0.35 × k_forward ≈ 0.810147 s⁻¹ and b = k_reverse ≈ 0.725300 s⁻¹. The initially empty independent site has θ(t) = a[1 − exp(−(a+b)t)]/(a+b), yielding θ(12 s) ≈ 0.527629. Compare this with the open endpoint and check a + b against the relaxation rate. The four-site trajectory has sampling noise.

For fixed-charge CHE rates, use the unshifted open network in `network.document` with `network.che`. Supply finite numeric reference energies in eV before either CHE shifts or grid interpolation. Set both electrode scales, both pH values, the temperature, reference evidence and the transfer coefficient of each exchanging step. Keep electron and proton activities at unity. A grand-energy grid, separate inventory or activity overrides for those reservoirs would apply the conditions twice. Supplied rates cannot represent CHE exchange. Use mapped steps for these reactions. See [electrode scales and correction accounting](../../chem-electrocatalysis/SKILL.md).

```json mcp=chem_compute_campaign_plan_followups case=spatial_che_protocol
{
  "task": {
    "task_id": "che-staged",
    "task_family": "microkinetics",
    "gate_status": "PASS",
    "handoff": {
      "model": "lattice_kmc",
      "document": {
        "lattice": {
          "mode": "periodic",
          "source": "synthetic independent sites",
          "shape": [4],
          "periodic": [true],
          "basis": [
            {"id":"a","site_type":"A","initial":"*"}
          ]
        },
        "site_types": {
          "A": ["*","H*"]
        },
        "rules": [
          {
            "id": "adsorb",
            "roles": [
              {"site_type":"A","before":"*","after":"H*"}
            ],
            "rate": {"mode":"open_network","ts":"ads","factor_per_assignment":1,"mapping_source":"one independent site"},
            "local_balance": {"delta_omega_ev":0.04,"source":"paired CHE adsorption"}
          }
        ],
        "network": {
          "source": "synthetic reference MKM",
          "evidence_kind": "synthetic",
          "site_type_pools": {"A":"A"},
          "document": {
            "model": "open",
            "pools": {"A":1},
            "initial": {"*":1,"H*":0},
            "time_s": 12,
            "residual_tolerance_s_inv": 0.000001,
            "species": {
              "*": {"formula":"","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
              "H*": {"formula":"H","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
              "e": {"formula":"","charge":-1,"sites":{},"g_ev":0,"activity":1,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
              "H+": {"formula":"H","charge":1,"sites":{},"g_ev":0,"activity":1,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"}
            },
            "steps": [
              {
                "ts": "ads",
                "reactants": {"*":1,"e":1,"H+":1},
                "products": {"H*":1},
                "forward_barrier_ev": 0.76,
                "imaginary_modes": 1,
                "connectivity_evidence": "analytic",
                "unit": "eV",
                "temperature_k": 300,
                "method_profile": "analytic",
                "reference_state": "1bar"
              }
            ]
          },
          "che": {
            "model": "linear_free_energy",
            "temperature_k": 300,
            "reference_ref": "synthetic CHE",
            "electron": "e",
            "proton": "H+",
            "convention": {"potential_scale":"RHE","potential_reference_scale":"SHE"},
            "ph": 7,
            "ph_reference": 0,
            "potential_v": 0.04,
            "potential_reference_v": 0,
            "transfer_coefficients": {"ads":0.5},
            "ph_range": [0,14]
          },
          "potential_protocol": {
            "stages": [
              {"end_time_s":3,"potential_v":0.04},
              {"end_time_s":12,"potential_v":-0.04,"ph":12}
            ],
            "evidence": "synthetic pH and voltage steps"
          }
        },
        "seeds": [1,3],
        "equilibration_s": 2,
        "end_time_s": 12,
        "thermodynamics": {"temperature_k":300,"reference_state":"1bar","source":"synthetic independent sites"}
      },
      "options": {"event_budget":1,"include_checkpoint":true}
    }
  }
}
```

At 300 K the paired reaction has ΔG = +0.04 eV then −0.04 eV. The barriers are 0.78/0.74 then 0.74/0.78 eV. The first stage must match the target and later stages use the target pH when omitted. Remove the protocol for a single condition. Pass the partial checkpoint as `handoff.checkpoint`, raise `event_budget` to 1000 and compare the final windows and checkpoint with a direct run. Compare each stage's `rates[].che` with the corresponding open-network prediction. Keep `input_receipt.che_sha256` and the protocol digest. A changed pH, voltage, reference, rate or stage requires a fresh trajectory. If a reference barrier fails, review the saddle and both minima before applying shifts. The synthetic rates test implementation and carry no constant-potential qualification.

For piecewise-constant conditions in one trajectory, set `document.network.potential_protocol`. The internal solver and the local kmos and kmcos adapters support these stages and carry occupancy through each switch. End times in seconds strictly increase and the last equals `document.end_time_s`. The first stage uses the CHE or grid target and reference activities. Later stages can replace individual dimensionless reservoir activities for that interval. Omitted values use the reference. Use the internal solver for integrated exposure, replica detail, local coordination or local flux, sampling-tolerance reviews, finite-size and rate-sample studies, and larger cells.

For the CHE example, use `backend="kmos"` or `backend="kmcos"` with `stop_time_s=3` and `event_budget=1000`. After checking the first switch, pass back the checkpoint with the same backend and remove the stop time. Compare `native_receipt.readback_sha256` with a direct run on that backend. Across backends compare rates and ensemble statistics. For an internal rate study, change the unshifted saddle in the sample network and keep the shared condition definition. Check each sample's network, CHE and protocol digests before resuming a subset with `advance_samples`.

```json mcp=chem_compute_campaign_plan_followups case=spatial_potential_protocol
{
  "task":{"task_id":"spatial-potential-protocol","task_family":"microkinetics","gate_status":"PASS","handoff":{
    "model":"lattice_kmc",
    "document":{
      "lattice":{"mode":"explicit","source":"synthetic single-site reference","sites":[{"id":"a","site_type":"A","initial":"*"}]},
      "site_types":{"A":["*","C"]},
      "rules":[{"id":"adsorb","roles":[{"site_type":"A","before":"*","after":"C"}],
        "rate":{"mode":"open_network","ts":"ads","factor_per_assignment":1,"mapping_source":"single-site adsorption"}}],
      "network":{"source":"synthetic reference MKM","evidence_kind":"synthetic","site_type_pools":{"A":"A"},
        "document":{"model":"open","pools":{"A":1},"initial":{"*":1,"C":0},"time_s":2.5,"residual_tolerance_s_inv":0.000001,
          "species":{
            "*":{"formula":"","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
            "C":{"formula":"C","charge":0,"sites":{"A":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"},
            "C(g)":{"formula":"C","charge":0,"sites":{},"g_ev":0,"activity":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"}},
          "steps":[{"ts":"ads","reactants":{"C(g)":1,"*":1},"products":{"C":1},"forward_barrier_ev":0.76,"imaginary_modes":1,"connectivity_evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"analytic","reference_state":"1bar"}]},
        "potential_response":{"model":"linear_grand_free_energy_interpolation","potential_scale":"synthetic scale","potential_v":0,"reference_potential_v":0,
          "temperature_k":300,"method_profile":"analytic","reference_state":"1bar","points":[
            {"potential_v":0,"surface_ev":{"*":0,"C":0},"transition_ev":{"ads":0.76},"evidence":"synthetic reference"},
            {"potential_v":0.2,"surface_ev":{"*":0,"C":-0.06},"transition_ev":{"ads":0.72},"evidence":"synthetic shifted"}]},
        "potential_protocol":{"evidence":"synthetic zero-feed then two operating points","stages":[
          {"end_time_s":0.5,"potential_v":0},
          {"end_time_s":1.5,"potential_v":0.1,"reservoir_activities":{"C(g)":0.35}},
          {"end_time_s":2.5,"potential_v":0.2,"reservoir_activities":{"C(g)":0.12}}]}},
      "seeds":[1,3,7,9,12,19,22,30],"equilibration_s":0,"end_time_s":2.5,"production_blocks":4
    },
    "options":{"event_budget":1000,"stop_time_s":0.5,"include_checkpoint":true,"detail":"compact",
      "diagnostics":{"competition":{"channels":{"adsorption":{"rule_id":"adsorb","direction":"forward"},"desorption":{"rule_id":"adsorb","direction":"reverse"}}}}}
  }}
}
```

Call the staged example directly as shown for the internal solver. For each native cross-check, start a separate trajectory by adding `"backend":"kmos"` or `"backend":"kmcos"` to `task.handoff.options`. The first call stops at 0.5 s with zero events. Later positive rates allow the vacant site to evolve. In the native result, inspect `replicas[].stage_switches` for the absolute switch time, accepted event count and occupancy digest. Copy the checkpoint into `task.handoff.checkpoint` and set `stop_time_s=1.5` to inspect the next switch. To finish, use that checkpoint and remove `stop_time_s`.

For a native event page, select a seed from a replica with accepted events and add `"native_event_page":{"seed":1,"offset":0,"limit":1}` to the options, replacing `1` if needed. Keep the same horizon and trajectory while passing each returned `next_offset` into the following request. Rows give time in seconds, zero-based stage index, rule, direction and role sites. `next_offset=null` ends the currently available prefix. For a budget-truncated result, resume before requesting additional events.

Read `potential_protocol.stages[].rates` for each condition and `windows.production` for time-weighted coverage, flux and first passage. Top-level `rates` describe the first stage. `row_offset` and `row_limit` page each stage's rate table in compact output. Malformed boundaries and out-of-grid targets block execution. A changed condition requires a fresh trajectory. [kMC observations and replica checks](kmc-observation-and-replicas.md)

The protocol assumes the same spatial topology and pair energies throughout. With local detailed balance, declare the first stage's grand-energy change using its activities. Later changes are derived from the same energy grid and reservoir activity ratios. Zero activity can disable an event direction. If a rule explicitly claims reversible local balance, both rates must remain positive at each stage. A production window that crosses a switch gives driven trajectory statistics. `sampling_tolerance` for steady production requires all switches to precede that window. Within each stage the next-event clock uses the constant total propensity in the current state. At a deterministic switch the remaining unit-exponential hazard can be resampled by memorylessness. This is the piecewise-constant case of integrated intensities for time-dependent reactions. [Anderson, 2007](https://doi.org/10.1063/1.2799998)

For joint rate and finite-size uncertainty, supply `options.rate_study` and `options.size_study`. If a rate sample changes the reference energies or barriers for a potential-dependent model, include its matching `potential_response` grid in that sample. The potential scale, target, reference, temperature and grid coordinates must agree across samples. Each sample returns its own grid digest. Use independent seed sets for independent sampling, or the same ordered replica seeds within each size for paired comparisons. The outputs describe uncertainty under the supplied parameter samples and protocol.

For tracked rules, `first_passage.checkpoints` reports the empirical chance of a first event by each quarter of a complete physical window. The exact intervals are pointwise and apply across independent replicas. `median_wait_s` is available when half the full ensemble hit. Use `options.detail="replicas"` to see the first wait in seconds from each window or block start, elapsed observation for right-censored replicas and absorption before a hit. A budget-truncated window has incomplete observations and withholds the ensemble probability. Resume with the v4 checkpoint to continue the same first-event history.

Use `options.diagnostics.competition` for mutually exclusive first outcomes. Give each channel one rule ID and direction or a list of distinct directional paths. Give parallel rules sharing the same surface transition and reservoir exchange distinct, physically sourced `pathway` names. The compiler rejects accidental duplicates. With `origin="trajectory"`, earlier hits leave the risk set for later windows or blocks. With `origin="window"`, every window poses a new first-hit question. At a complete horizon, cumulative incidence divides first hits of each cause by the initial risk set, including absorptions without a hit. Budget stops withhold incidence until the horizon is sampled. When a truncated trajectory may have missed the start, `risk_set_at_start` is null and `risk_set_unknown_replica_count` counts the unresolved replicas.

For incidence conditional on still being able to evolve at the window start, set `condition_on_nonabsorbed_start=true` in that competition definition. Inspect `nonabsorbed_start` and the conditional incidence alongside the original cohort incidence. The conditional denominator removes prior absorptions; an absorption during the window remains an observed nonhit. Both estimates require a sampled horizon. The conditional calculation is unavailable for an empty or unresolved active cohort.

The following synthetic example groups two irreversible forward paths and one irreversible reverse path into two first-outcome channels.

```json mcp=chem_compute_campaign_plan_followups case=spatial_competition
{
  "task": {
    "task_id": "synthetic-competition", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "lattice_kmc",
      "document": {
        "lattice": {"mode":"explicit","source":"synthetic competing exits","sites":[{"id":"s","site_type":"A","initial":"*"}]},
        "site_types": {"A":["*","P","Q"]},
        "rules": [
          {"id":"p","pathway":"direct","roles":[{"site_type":"A","before":"*","after":"P"}],"rate":{"mode":"supplied","forward_s_inv":1.5,"reverse_s_inv":0,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic"}},
          {"id":"p2","pathway":"alternative","roles":[{"site_type":"A","before":"*","after":"P"}],"rate":{"mode":"supplied","forward_s_inv":0.5,"reverse_s_inv":0,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic"}},
          {"id":"q","roles":[{"site_type":"A","before":"Q","after":"*"}],"rate":{"mode":"supplied","forward_s_inv":0,"reverse_s_inv":1,"unit":"s^-1","source":"analytic","evidence_kind":"synthetic"}}
        ],
        "seeds":[1,3], "equilibration_s":0, "end_time_s":4, "production_blocks":4
      },
      "options":{"event_budget":1,"stop_time_s":0.05,"detail":"replicas",
        "diagnostics":{"competition":{"condition_on_nonabsorbed_start":true,"channels":{"P":[{"rule_id":"p","direction":"forward"},{"rule_id":"p2","direction":"forward"}],"Q":{"rule_id":"q","direction":"reverse"}}}}}
    }
  }
}
```

Continue with the returned checkpoint, remove the short `stop_time_s`, and preserve the diagnostic options. Check the directions under each channel's `paths` and sum the final cumulative incidences. The directional counts include all sampled events, and `events_after_first_in_window` counts events after any channel first fires in the window. Each path's complete-window flux is in events per replica per second. First-hit estimates depend on initial occupancy and the rate model. A finite upper interval with zero hits describes sampling uncertainty for an enabled channel.

For selectivity supply `handoff.options.selectivity` with named reservoir products and positive weights in `products`, a `basis` of `gross_production` or `net_production`, and the `source` of the weighting. Inspect `mean_flux_molecules_per_s`, the weight and the fraction for each product in `windows.production.selectivity`. The ratio uses ensemble fluxes. Use gross production when reporting all formation events, and net production for signed reservoir exchange with nonnegative production for every selected species. Zero total product flux or net consumption leaves fractions undefined. Inspect the defined block count and lag-1 correlation before using block errors.

Block error receipts also expose `block_count`, `effective_block_count` and `effective_block_fraction`. The effective count applies the observed lag-1 correlation to each replica's production-block series and is a sampling diagnostic. It does not certify independent samples or change the reported standard error. A low fraction calls for longer windows, more production blocks or additional independent seeds before comparing close rates or selectivities.

For a first/last production-block drift check, add `selectivity` to
`options.sampling_tolerance` alongside coverage, pair probability and TOF.
Use fractions: 0.01 means one percentage point. Inspect
`windows.production.block_sampling.first_last_comparison.observables.selectivity`.
The two blocks share trajectories; this is a point comparison, not a test
of steady state. Missing definitions or undefined endpoint ratios cannot pass.
On historical replay a `within_tolerance` report **without** the selectivity
entry did not check it. If you retained the complete checkpoint, pass it
with the same document and explicit product definition and tolerance to the
direct lattice operation. It can report the blocks without resampling. An
aggregate production ratio alone cannot recover the first and last blocks.

Check `paired_flux_uncertainty` for the approximate Fieller interval and paired standard error. `covariance_effect_on_standard_error` gives the paired standard error minus the standard error computed with zero product covariances. Positive values indicate that covariance enlarges the estimated error. If the total weighted flux cannot be distinguished from zero, the bounded interval is withheld. `paired_block_flux_uncertainty` uses contemporaneous product fluxes and assumes weak correlation between the blocks. For independent size ensembles, add `options.size_study.tolerance.selectivity` to compare like-for-like fractions.

For a controlled synthetic lattice with no MD or representative periodic-frame parent, bind an open MKM task using `spatial_from_task`, its exact system reference and named reservoir products. Supply an explicit lattice with matching source, `network.evidence_kind="synthetic"` and a complete map of lattice site types to MKM site pools. Complete the example with the site states in `site_types` and the elementary-step mappings in `rules`. The bridge restores the standard-state rates and applies reservoir activities once. This route tests kinetic agreement on caller-defined sites. An MD-linked geometry still requires its verified frame and particle map.

To compare a **saved sweep point**, use that page's task ID in both
`depends_on` and `spatial_from_task.task_id`. Add the zero-based absolute
grid `condition_index` to `spatial_from_task`, e.g. 3 for the page
`{"offset":3,"limit":1,"detail":"full"}`. Append the spatial child alone
via `since_token` and `changes`. A summary or an adjacent page cannot supply
time-integrated production: the selected full prediction must contain the
window-start sample if equilibration is nonzero, and the same end time.
Read `mean_field_comparison.condition` for the selected grid, potential scale,
pH and temperature. Compare window means, not the instantaneous flux shown
in a sweep plot. Different conditions have separate spatial design digests.

```json mcp=chem_compute_campaign_plan_followups case=synthetic-sites-from-mkm
{
  "task": {
    "task_id": "geometry", "task_family": "microkinetics", "gate_status": "PASS",
    "depends_on": ["mkm"],
    "spatial_from_task": {
      "task_id": "mkm", "mapping_ref": "controlled-lattice", "products": ["product", "alternative"]
    },
    "handoff": {
      "model": "lattice_kmc",
      "document": {
        "network": {"site_type_pools": {"A": "M"}, "evidence_kind": "synthetic"},
        "lattice": {
          "mode": "explicit", "source": "controlled-lattice",
          "sites": [{"id": "first", "site_type": "A", "initial": "*"}]
        },
        "seeds": [6, 18, 31, 48], "equilibration_s": 1.0, "end_time_s": 8.0
      },
      "options": {"event_budget": 10000, "detail": "replicas"}
    }
  }
}
```

For a fixed-potential parent, keep `che` or `potential_response` on the
**open** model only. The bridge restores the unshifted energies, barriers
and requested sample times, then applies the same convention through the
kMC mapper once. Do not copy a shifted barrier into a new reference model.
Check `input_receipt.che_sha256` or `potential_response_sha256` against a
direct run, then inspect `rates[].provenance` for the actual shifts or
interpolation bracket. Equivalent SHE/RHE descriptions can give the same
directional rates while retaining different input evidence. Neither permits
an independent electron/proton inventory on a CHE site model.

Use `options.diagnostics.local_flux` to count an event direction when at least one external neighboring site matches a declared type, occupation and edge kind immediately before the event. Read the matched count and signed reservoir flux alongside residence-time coverage, block errors and paired-block correlation. Predicates may overlap. `active_site_contributions` allocates each matched event equally to the sites whose occupations change, then divides by the number of sites of each type. With `detail="replicas"`, `replica_blocks` gives matched counts and neighbor-state coverage in production-block order. A product contribution fraction needs a positive product flux resolved by an approximate 95% t interval across independent replicas and a bounded overall Fieller interval.

Use `options.diagnostics.coordination` to condition a neighbor count on the occupied time of a selected central site type and state. Set `orientation` to `outgoing`, `incoming`, or `undirected`. The result gives mean neighbors per occupied central site, a delete-one-replica error when supported, and the connected pair correlation. No observed central occupation leaves the estimate unset. A valid topology with no matching edges gives zero when the central state is observed. Use a supercell with distinct periodic neighbors if a short repeat aliases an edge.

Use `options.rate_study` to compare coverage across supplied fitted or sampled open networks at one mapped condition. Bind every sample to its source and keep activities, temperature, stoichiometry and site mapping fixed. Add `options.size_study` to repeat the same rate samples across periodic shapes. With `seed_design="common"`, reuse the ordered replica seeds across rate samples of each shape. With `"independent"`, supply disjoint `seeds` and one `larger_seeds` row per larger shape for each sample. Each size reports paired or independent trajectory noise and the remaining between-sample variance. `exposure_rule` can name a tracked rule in `document.track_exposure`. A size at which all samples have zero exposure to that rule withholds its variance comparison. A comparison also indicates when there is no observed variation or the variance is unresolved below trajectory noise.

Use `rate_study.advance_samples` to advance a subset while retaining other sample checkpoints. Change that list between calls and keep the lattice, diagnostic definitions, rates and seeds fixed. On a damaged child, recover the intact study checkpoint identified by sample and size in the error. In `detail="compact"`, use `row_offset` and `row_limit` to page standard result tables. Request the next page with a completed checkpoint and use each window's `row_counts` to see whether that table has more rows.

For size sensitivity, set `options.size_study.larger` to successively larger periodic shapes with disjoint replica seeds and `size_study.tolerance` to the physical tolerances for coverage, pair probability and TOF. Inspect `finite_size.adjacent_comparisons`. Each observable family reports the largest point difference and separate uncertainty evidence from approximate Welch intervals with a Bonferroni adjustment within that family. Sparse replicas, zero estimated variance and intervals crossing the tolerance boundary can leave the comparison unresolved. Adjacent comparisons share ensembles. Resume a partial size study by passing the entire returned checkpoint and the same study definition. The event budget applies to each replica on each call, and `stop_time_s` is an absolute time. Once any replica has passed a proposed stop time, use a later stop time.

### 只有可逆速率表：热平衡环路是否自洽？

同一温度、标准态和参照下，封闭、无外驱动的独立单点状态转变可用下例复核。填写 `thermodynamics` 和正逆速率，不需要编造状态能或逐步 ΔG。下例三条路径均为合成数据，A→B→C→A 的正逆速率比乘积是 2×3/4，而非 1。

```json mcp=chem_compute_campaign_plan_followups case=closed-rate-cycle
{"task":{"task_family":"microkinetics","task_id":"ring","gate_status":"PASS","handoff":{
 "model":"lattice_kmc","options":{"event_budget":100},"document":{
 "lattice":{"mode":"explicit","source":"synthetic","sites":[{"id":"1","site_type":"top","initial":"A"}]},
 "site_types":{"top":["A","B","C"]},"thermodynamics":{"temperature_k":300,"reference_state":"1 bar","source":"synthetic"},
 "seeds":[7],"equilibration_s":0,"end_time_s":1,
 "rules":[
 {"id":"ab","roles":[{"site_type":"top","before":"A","after":"B"}],"rate":{"mode":"supplied","unit":"s^-1","forward_s_inv":2,"reverse_s_inv":1,"source":"example","evidence_kind":"synthetic"}},
 {"id":"bc","roles":[{"site_type":"top","before":"B","after":"C"}],"rate":{"mode":"supplied","unit":"s^-1","forward_s_inv":3,"reverse_s_inv":1,"source":"example","evidence_kind":"synthetic"}},
 {"id":"ac","roles":[{"site_type":"top","before":"A","after":"C"}],"rate":{"mode":"supplied","unit":"s^-1","forward_s_inv":4,"reverse_s_inv":1,"source":"example","evidence_kind":"synthetic"}}]}}}}
```

查 `required_followups[0].local_detailed_balance.cycle_balance`。逐步 `checked` 不等于全环通过。检查以输入速率而不是采样事件计数为准，对每个独立基本环沿指定方向累加 ln(k正/k逆)，用 `log_ratio_tolerance` 比较。上例 `inconsistent`，最大绝对残差约 0.4055。按 `worst_cycle` 核对各步方向和参照（最多列 32 步），不能单凭残差认定哪条速率错。无环返回 `no_cycles`。有储库交换、开放网络、多点耦合或非正速率时返回 `not_assessed`。外驱动下非零环流不自动表示数据错误，速率自洽也不能证明已达到平衡。

## Candidate-specific CHE coverage and product selectivity · 吸附自由能接入动力学网格

First run `adsorption-backfill` in the [electrocatalysis Skill](../../chem-electrocatalysis/SKILL.md).
Replace the empty `periodic_state.free_energy` below with its complete returned object. In a
`bridge_batch`, keep a separate `periodic_review` parent for each candidate receipt and make only
its own grid depend on that ID. Include both IDs in `detail_ids`. Supply the same system, species,
temperature, reference and method on each link. A single signed state supplies the missing
`g_ev` before evaluating the grid. Static energies, reference coefficients and hashes are checked
again. An explicit potential-response grid or replacement temperature energies would overwrite
this input and are rejected.

**从 VASP 静态与振动自由能复用动力学参数** · For a stored `periodic_review`
parent, append only a new open network in `changes` with the saved
`since_token`, matching `depends_on` and `reference_from_task_id`.
For the synthetic `archived-static-path` table (with separately checked
trajectory identity for both states), select only H* by replacing
`handoff.periodic_state` with `{"system_ref":"surface","selected_species":["H*"]}`.
Remove the H* species entry and its missing energy. Static bonds and local
frequencies alone cannot establish trajectory identity.

If **all** model energies and barriers use exactly the selected rows'
temperature, unit, method and standard state, set
`handoff.inherit_periodic_context=true` and omit `temperature_k`, `unit`,
`method_profile` and `reference_state` from species and steps. Keep
independently established barriers, reservoirs, activities, composition,
initial state and evidence. Never use this option to convert units.
The CHE block may omit `temperature_k`; with a signed CHE profile also
omit `reference_ref`, `ph_reference` and the **pair** `potential_reference_v`
and `convention.potential_reference_scale`. These come from the reference,
not a shifted path point. Still specify target scale, voltage, pH, transfer
coefficients and sweep. Check the resolved `condition_context`
and returned reference before comparing models.

For a signed state with an explicit `energy_kind`, use `gibbs` only after checking
the thermal terms at the network temperature. Put `total_energy` or `e_0_energy`
on the raw static points. To check the boundary, set the state in
`adsorption-backfill` to `energy_kind="electronic"` and `delta_frequency_ev=0`.
The electronic observation remains readable. Passing that receipt to the grid
must return `free_energy_requires_gibbs_basis`. Restore the original verified
terms and submit the fresh receipt to repeat all four conditions. A supported
cluster aggregation energy alone supplies neither a migration barrier nor a rate.

Keep the same energy basis throughout the selected source, including nested
`parsed` and `energy_source` records. For several signed states on one slab,
check that the shared bare slab and each named reservoir retain consistent
energies, settings and geometry. If distinct structures come from one file,
identify each frame explicitly in its point and evidence. On a conflict,
rebuild the affected rows from the verified frames before resuming the solver.

```json mcp=chem_compute_campaign_plan_followups case=adsorption-che-grid
{
  "task": {
    "task_id": "synthetic-H-grid",
    "task_family": "microkinetics",
    "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "pools": {"M":1},
      "initial": {"*":1,"H*":0},
      "time_s": 8,
      "residual_tolerance_s_inv": 1e-8,
      "species": {
        "*": {"temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE","formula":"","sites":{"M":1},"charge":0,"g_ev":0,"evidence":"fixture"},
        "H*": {"temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE","formula":"H","sites":{"M":1},"charge":0,"evidence":"fixture"},
        "H+": {
          "temperature_k": 300,
          "unit": "eV",
          "method_profile": "test",
          "reference_state": "CHE",
          "formula": "H",
          "sites": {},
          "charge": 1,
          "g_ev": 0,
          "evidence": "fixture",
          "activity": 1
        },
        "e": {
          "temperature_k": 300,
          "unit": "eV",
          "method_profile": "test",
          "reference_state": "CHE",
          "formula": "",
          "sites": {},
          "charge": -1,
          "g_ev": 0,
          "evidence": "fixture",
          "activity": 1
        },
        "H2": {
          "temperature_k": 300,
          "unit": "eV",
          "method_profile": "test",
          "reference_state": "CHE",
          "formula": "H2",
          "sites": {},
          "charge": 0,
          "g_ev": 0,
          "evidence": "fixture",
          "activity": 0
        },
        "C2H4": {
          "temperature_k": 300,
          "unit": "eV",
          "method_profile": "test",
          "reference_state": "CHE",
          "formula": "C2H4",
          "sites": {},
          "charge": 0,
          "g_ev": 0,
          "evidence": "fixture",
          "activity": 1
        },
        "C2H6": {
          "temperature_k": 300,
          "unit": "eV",
          "method_profile": "test",
          "reference_state": "CHE",
          "formula": "C2H6",
          "sites": {},
          "charge": 0,
          "g_ev": 0,
          "evidence": "fixture",
          "activity": 0
        }
      },
      "steps": [
        {
          "temperature_k": 300,
          "unit": "eV",
          "reference_state": "CHE",
          "method_profile": "test",
          "reactants": {"*":1,"H+":1,"e":1},
          "products": {"H*":1},
          "ts": "tsC",
          "forward_barrier_ev": 0.65,
          "connectivity_evidence": "tsC.irc",
          "imaginary_modes": 1
        },
        {
          "temperature_k": 300,
          "unit": "eV",
          "reference_state": "CHE",
          "method_profile": "test",
          "reactants": {"H*":1,"H+":1,"e":1},
          "products": {"H2":1,"*":1},
          "ts": "hey",
          "forward_barrier_ev": 0.71,
          "connectivity_evidence": "synthetic lumped hey",
          "imaginary_modes": 1
        },
        {
          "temperature_k": 300,
          "unit": "eV",
          "reference_state": "CHE",
          "method_profile": "test",
          "reactants": {"H*":2,"C2H4":1},
          "products": {"C2H6":1,"*":2},
          "ts": "hyd",
          "forward_barrier_ev": 0.68,
          "connectivity_evidence": "synthetic lumped hyd",
          "imaginary_modes": 1
        }
      ],
      "che": {
        "temperature_k": 300,
        "potential_v": 0,
        "potential_reference_v": 0,
        "ph": 0,
        "ph_reference": 0,
        "convention": {"potential_scale":"SHE","potential_reference_scale":"SHE"},
        "electron": "e",
        "proton": "H+",
        "transfer_coefficients": {"tsC":0.5,"hey":0.5},
        "model": "linear_free_energy",
        "reference_ref": "fixture",
        "potential_range_v": [-0.25,0.25],
        "ph_range": [0,14]
      },
      "sample_times_s": [0,4,8],
      "periodic_state": {"species":"H*","free_energy":{},"system_ref":"fixture-h"},
      "condition_sweep": {"potentials_v":[-0.08,0.08],"ph_values":[0,2]},
      "page": {"limit":4},
      "steady_review": {"initials":[{"*":0,"H*":1}],"coverage_tolerance":1e-7,"product":"H2","products":["H2","C2H6"],"step_ev":0.00001}
    }
  }
}
```

This is a synthetic Volmer–Heyrovsky model with a lumped ethylene hydrogenation sink.
Read each `conditions[].prediction` separately. With zero product activities, test
`k_ads(1−θ) − (k_des+k_hey)θ − 2 k_hyd θ² = 0`. The rates per reference site per second are
`k_hey θ` for H₂ and `k_hyd θ²` for C₂H₆ at unit ethylene activity. Check their sum against
half the electron uptake and normalize positive product fluxes for molar selectivity. Compare
the end states from both initial coverages. A failed point leaves other conditions intact.
Restore the missing source, mode or barrier before retrying the affected child. This exercise
does not verify a catalyst, an elementary hydrogenation mechanism or a constant-potential surface.

### Two signed adsorbates from one energy table

A list in `periodic_state.species` selects the full set of surface rows in the
receipt by name, not by row number. This lets you omit those species from
`handoff.species`. The solver uses their checked formula, site counts, charge,
method, temperature, reference and `delta_g_ev`. Keep independent barriers,
reservoirs and initial populations in the network. To use only a subset of a checked table, use
`periodic_state.selected_species` instead of `species`; omit unselected
alternatives from the network.

For a synthetic check, copy H* in `adsorption-backfill` as H_bridge*. Change both
state IDs (row and adsorbed point), set the new adsorbed energy to −115.87 eV,
replace its artifact hash and corresponding evidence entry by 64 lowercase b's,
and set `delta_static_ev=-0.01`. Use the same support and H₂ reference with
coefficient −0.5. Add this `che_profile` to the free-energy request:

```json
{"basis":"cumulative_from_common_reference","reference_ref":"CHE",
 "reference":{"scale":"RHE","potential_v":0,"ph":7},
 "conditions":[{"scale":"RHE","potential_v":0.3,"ph":7}],
 "counts":{"H*":{"electrons":1,"protons":1},"H_bridge*":{"electrons":1,"protons":1}}}
```

Insert the **entire** successful result in `periodic_state.free_energy` below.
At 300 K and pH 7, the baseline 0 V vs RHE is −0.4166850053263134 V vs SHE.
The target here is 0.02 V vs SHE at pH 0. The two baseline energies are −0.01
and +0.03 eV, **not** the plotted +0.29 and +0.33 eV. Check `rates[].reaction_ev`:
adsorption is +0.01 eV and the hop is +0.04 eV (reverse barrier 0.58 eV).
The hop exchanges no reservoir particles. Snapshot coverage is not a turnover rate.

```json mcp=chem_compute_campaign_plan_followups case=signed-surface-pair
{"task":{"task_id":"two-positions","task_family":"microkinetics","gate_status":"PASS","handoff":{
 "model":"open","pools":{"M":1},"initial":{"*":1,"H*":0,"H_bridge*":0},
 "time_s":1,"residual_tolerance_s_inv":1e-8,
 "periodic_state":{"species":["H_bridge*","H*"],"system_ref":"fixture-h","free_energy":{}},
 "species":{
   "*":{"formula":"","charge":0,"sites":{"M":1},"g_ev":0,"evidence":"fixture","temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE"},
   "H+":{"formula":"H","charge":1,"sites":{},"activity":1,"g_ev":0,"evidence":"fixture","temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE"},
   "e":{"formula":"","charge":-1,"sites":{},"activity":1,"g_ev":0,"evidence":"fixture","temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE"}},
 "steps":[
   {"ts":"tsC","reactants":{"*":1,"H+":1,"e":1},"products":{"H*":1},"forward_barrier_ev":0.65,"connectivity_evidence":"synthetic adsorption","imaginary_modes":1,"temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE"},
   {"ts":"hop","reactants":{"H*":1},"products":{"H_bridge*":1},"forward_barrier_ev":0.62,"connectivity_evidence":"synthetic diffusion","imaginary_modes":1,"temperature_k":300,"unit":"eV","method_profile":"test","reference_state":"CHE"}],
 "che":{"temperature_k":300,"reference_ref":"CHE","model":"linear_free_energy",
   "electron":"e","proton":"H+","transfer_coefficients":{"tsC":0.5},
   "potential_v":0.02,"ph":0,"potential_reference_v":-0.4166850053263134,"ph_reference":7,
   "convention":{"potential_scale":"SHE","potential_reference_scale":"SHE"}}
}}}
```

**Reuse the same table for several networks in one batch.** In `bridge_batch.items`
put the complete table in the `handoff` of one `periodic_review` item, for example
`task_id="surface"`. For each open-network item, keep its own `steps` and `che`,
remove `free_energy` from `handoff.periodic_state` and add these two fields at
the item level, alongside `task_id`:

```json
{"depends_on":["surface"],"reference_from_task_id":"surface"}
```

Keep `species` and `system_ref` in the binding. Request the network IDs in
`detail_ids`. For the example above, compare targets 0.02 and 0.12 V vs SHE
at pH 0. The respective adsorption steps are +0.01 and +0.11 eV. Raising
the H* frequency term by 0.01 eV and regenerating the parent shifts both
values up by 0.01 eV. A failed parent withholds its children. If a child gives
`provide_one_periodic_energy_source`, remove its duplicate inline table, not
the dependency. Keep the existing raw static-point binding for electronic
reference energies; it cannot supply a signed thermal table.

If `periodic_che_reference_mismatch` appears, check temperature, reference name,
reference pH and the physical potential on the stated scale. Do not relabel
shifted energies or supply a second `g_ev`. For a shared slab or reservoir
conflict, reconcile the actual static sources before rerunning the pair.

## Fit and replay kinetic conditions

Resume with the unmodified checkpoint and the same physical conditions. A matching digest alone
cannot verify site balance, sampling times, gas labels or steady-state flags. Recover a consistent
checkpoint or restart from the measured initial state if these checks fail.

Open-network BDF solves reuse species indices for one or two distinct unit-power factors per direction. Repeated species and higher orders retain the full mass-action product. Keep the chemical stoichiometry intact, including site multiplicities. The optimization leaves integration tolerances and steady-state checks unchanged.

For a stiff fixed-reservoir network, use `steady_review` with distinct nonnegative starts, matched site capacities and a horizon long enough to verify the last half of each trajectory. `same_conservation_class` checks additional conserved amounts implied by surface stoichiometry. Each candidate reports the dominant real eigenvalue in the stoichiometrically reachable subspace, in s⁻¹. The stability label applies at interior candidates with a resolved residual. It describes the local linearization, with global uniqueness and attraction basins unassessed. Extend the horizon for unresolved drift and correct the initial amounts when site balance fails. For `potential_response`, both bracketing energy samples need nonnegative forward and reverse barriers. Read `interpolation_bracket_v` to check the interval. A contradictory saddle energy requires corrected evidence before interpolating that interval. The grid alone leaves constant-potential qualification unverified.

When requesting a degree of rate control, inspect `perturbation_failure` if the symmetric barrier probe cannot be evaluated. The unperturbed stationary review remains available. Choose a smaller physically valid step and check finite-difference convergence before reporting sensitivities. If the same review declares competing `products`, `degree_of_selectivity_control` gives each product's derivative of log molar net selectivity with respect to lowering the same shared transition-state energy by (k_BT). Positive resolved net fluxes are required at the baseline and both perturbations. A declared barrier covariance propagates locally to the production and selectivity uncertainties.

`residual_resolution_s_inv` reports the floating-point resolution scale implied by gross surface flux. Even exactly cancelling computed fluxes leave a requested tolerance below this scale unresolved. Inspect the original tolerance and the gross forward and reverse rates before interpreting an unresolved steady window or a fit score that uses steady data.

In an open network, use `lateral_interactions` for a quadratic mean-field excess free energy per reference site, `0.5 nᵀ W n`. Enter both directions of each off-diagonal term in the symmetric `interactions_ev_per_amount` matrix. Each coefficient is in eV per change in amount per reference site. The same species energy shift `W n` enters both sides' barriers, and a separate `coverage_barrier` can describe the common saddle shift. Inspect the instantaneous forward and reverse barriers and reaction free energy. A negative instantaneous barrier requires a valid energy model or a narrower condition range. Report any observed multiple stationary states with their starting coverages, conservation classes and local stability.

`film_boundary` optionally couples neutral reservoirs to a well-mixed finite layer. The declared reservoir activity, pressure ratio or ideal-solution concentration ratio gives the bulk activity. To use `ideal_solution`, specify `concentration_mol_L`, `standard_concentration_mol_L` and the evidence, and omit activity and pressure. Supply an independently sourced dimensionless activity for a non-ideal solution. Specify the initial dimensionless layer activity, the first-order exchange constant in s⁻¹ and the number of molecules per reference site per unit activity. The reported `yield_per_site` counts reaction exchange with the surface. `integrated_bulk_influx_per_site` counts bulk influx into the layer, with a separate inventory balance error. Use `film_activity_tolerance` for a film steady review and `film_activity_drift_tolerance` for a steady fit observation. This boundary assumes fixed bulk activity and constant conversion between inventory and activity. A spatial kMC replay requires an independently supplied spatial rate model when either dynamic boundary is active. [CatMAP interaction conventions](https://catmap.readthedocs.io/en/latest/topics/including_adsorbate_adsorbate_interactions.html)

Supply a complete reversible open network for this finite-layer fragment. The example uses the neutral reservoir `CO` and one adsorbed `CO*` species. For an electrochemical condition, also supply its CHE convention or tabulated potential response.

**Fragment:** Add to the matching complete open network.

```json mcp=chem_compute_campaign_plan_followups case=film-lateral
{
  "task": {
    "task_id": "finite-film-fixture", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "lateral_interactions": {
        "model": "quadratic_mean_field",
        "interactions_ev_per_amount": {"CO*": {"CO*": 0.04}},
        "evidence": "synthetic coverage energy"
      },
      "film_boundary": {
        "CO": {"initial_activity": 0.2, "exchange_s_inv": 0.5,
               "amount_per_site_per_activity": 2.0, "evidence": "synthetic film"}
      }
    }
  }
}
```

For piecewise constant potential, pH or bulk activity, discover `schema=potential_protocol` with `task_family=microkinetics`. Supply a complete open network and a CHE or tabulated-energy convention when varying potential. Only CHE supports a pH override. Each stage starts from the baseline potential, pH and bulk activities and applies the overrides stated in that stage. Supply dimensionless `reservoir.activities` with evidence for their standard state and any concentration conversion. For a finite film the bulk activity may jump, while the protocol carries the layer activity and surface amounts through the jump. Each segment's times are in seconds from that segment's start. The top-level yield sums reaction exchange over the protocol. Capacitive current, migration and transient double-layer physics require separate models. On failure inspect the segment index, correct the conditions and rerun.

Set `potential_protocol.selectivity_products` to declared reservoir product species when a staged trajectory has competing product channels. Each segment and the complete protocol report selectivity from signed net reservoir production integrated over their own durations. Net consumption or an unresolved denominator withholds the fraction. Read `denominator_resolution_per_site_s` for the numerical threshold, which is duration-weighted for the protocol. With `detail="summary"`, the segments retain condition evidence, endpoint inventories and signed yields. Read `condition_context` for the common temperature and reference state. Request `detail="full"` for sampled histories and individual rates. Both modes integrate the same trajectory. For stationary control, `steady_review` returns `degree_of_product_rate_control` and `degree_of_selectivity_control` for each declared product from the same paired barrier perturbations. Both derivatives are dimensionless and require resolved stationary product fluxes.

Set `potential_protocol.track_extents=true` to integrate net forward minus reverse flux per reference site, keyed by transition state. Both detail levels retain segment and cumulative `extent_per_site`. Check `reaction_pathway.reference_steps` for direction and connectivity. The solver checks each species change against these extents and checks film inventory over the entire pulse sequence. A negative net extent indicates reverse conversion during that interval. An endpoint rate alone cannot recover this integral. Recheck stoichiometry and state continuity after a balance error. See the [finite-film example](../../chem-electrocatalysis/SKILL.md) for a feed cut with net desorption. Leave the option off for ordinary trajectories.

Complete the following feed-step fragment with the surface network and two zero-activity product reservoirs. For the synthetic test the two release steps share the same adsorbed precursor. Correct an undeclared or surface product name and resubmit the same protocol if validation blocks it.

**Fragment:** Requires the surface network and both named product reservoirs.

```json mcp=chem_compute_campaign_plan_followups case=product-feed-step
{
  "task": {
    "task_id": "synthetic-product-feed-step", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "potential_protocol": {
        "evidence": "synthetic two-stage feed with competing outputs",
        "selectivity_products": ["B", "C"], "detail": "summary",
        "stages": [
          {"duration_s": 0.2, "reservoir": {"activities": {"CO": 0.5}, "evidence": "fixture standard"}},
          {"duration_s": 0.3, "sample_times_s": [0.0, 0.3], "reservoir": {"activities": {"CO": 3.0}, "evidence": "fixture standard"}}
        ]
      }
    }
  }
}
```

For a film coupled to an electrochemical stage sequence, inspect `film_inventory` across the complete sequence. Its signed reaction exchange and integrated bulk influx must account for the final minus initial film inventory in molecules per reference site. Supply unchanged film capacity and exchange coefficient across stages. Set a distinct evidence-backed stage bulk activity if the inlet changes with the potential. An explicit `exchange_s_inv=0` closes that layer to the bulk while retaining exchange with the surface. Such a layer conserves its inventory plus the amount transferred to the surface by reaction.

**Fragment:** Requires the matching open network and named reservoirs.

```json mcp=chem_compute_campaign_plan_followups case=reservoir-step
{
  "task": {
    "task_id": "synthetic-feed-step", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "potential_protocol": {
        "evidence": "synthetic two-step feed",
        "stages": [
          {"duration_s": 0.2, "reservoir": {"activities": {"CO": 0.5}, "evidence": "relative to fixture standard"}},
          {"duration_s": 0.3, "sample_times_s": [0.0, 0.3], "reservoir": {"activities": {"CO": 3.0}, "evidence": "relative to fixture standard"}}
        ]
      }
    }
  }
}
```

**Fragment:** Requires a complete network and matched electrochemical convention.

```json mcp=chem_compute_campaign_plan_followups case=electrochemical-step
{
  "task": {
    "task_id": "che-step-fixture", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "potential_protocol": {
        "evidence": "synthetic CHE voltage step",
        "stages": [
          {"potential_v": 0.08, "duration_s": 0.002, "sample_times_s": [0.0, 0.001]},
          {"potential_v": -0.06, "duration_s": 0.005, "sample_times_s": [0.0, 0.002]}
        ]
      }
    }
  }
}
```

### Compare pulse windows · 复用阶跃电位或进料程序，对比净产量与时均速率

For a saved continuous `potential_protocol`, including `detail:"summary"`,
inspect the task ID alone to find stage count and species in
`kinetic_protocol_options`. This is **not** an independent condition sweep.
Replace the batch references and token below. The synthetic example assumes
four stages, an H+ reservoir and H* on the surface.

```json mcp=chem_compute_campaign_plan_followups case=recorded-protocol-comparison
{"task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"segments",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"pulse","kinetic_protocol":{
   "species":"H+","surface_species":"H*","include_plot":true,
   "windows":[{"first_stage":1,"last_stage":2},{"first_stage":3,"last_stage":4}]
 }}}}}
```

Select one or two contiguous windows of whole stages, **one-based and
inclusive**. Omitting `windows` covers the complete program. Each
`kinetic_protocol.windows` entry sums signed reaction exchange
(positive production, negative consumption) per reference site and
divides by actual duration. `second_minus_first` uses the requested order.
Compare starting and final surface amounts: the second pulse inherits
the state and is not an independent replicate. `stages[].endpoint_rate_per_site_s`
is not the mean. The editable `plot.document` uses disconnected stage means,
not transient samples or interpolated values. Film bulk influx and stored
inventory are separate from reaction exchange. No current, efficiency
or steady-state qualification is inferred.

**脉冲窗口产物选择性** · An existing `potential_protocol.selectivity_products`
list fixes the denominator for both windows. Read `product_net_yield_per_site`
and `selectivity` in each window for the signed integrated molar yields and
fractions, not an average of stage fractions. Negative net production for
any declared product or an unresolved denominator withholds fractions.

**脉冲周期内各基元步对产物周转的净贡献** · When
`kinetic_protocol_options.step_exchange_available` is true, add
`"include_step_exchange":true` inside `kinetic_protocol` above. Read
`exchange_steps` for the written direction and connectivity evidence.
Each `windows[].step_exchange` entry multiplies the recorded forward-minus-reverse
extent by the selected reservoir species’ signed stoichiometric coefficient.
The sum over TS gives that window’s net yield per reference site. A negative
extent of an adsorption step can **produce** gas. These signed terms are
not gross production, branching fractions or proof of a mechanism.
Without recorded extents, net totals remain available; a new simulation
with `potential_protocol.track_extents=true` would be needed for attribution.

### Independent conditions

Discover `schema=condition_sweep` for independent conditions over temperature, potential, pH and reservoir activity. Supply complete, referenced species and barrier free energies for each requested temperature. A tabulated potential response remains isothermal. The grid varies reservoir cases fastest, then pH, potential and temperature. Each named `reservoir_cases` row replaces the specified dimensionless activities for that condition and keeps the others at baseline. Set electron and proton conditions through CHE. Every condition starts from the original initial state. A page attempts at most `limit` conditions and reports evaluated and failed counts, with failed rows identified by index and reason. Film summaries retain the final layer activities. Keep the source inputs and reuse `next_cursor` after each page, or request a specific `offset` with `limit=1` and `detail="full"` for evidence. A changed grid invalidates the cursor. Store completed pages externally and resume with the last cursor after interruption. The sweep is a forward prediction, with separate fit and experimental validation requirements.

### Export one condition page without transcribing results

Read `condition_context` for the method, reference state, time and any electrochemical
reference. Each target voltage travels with its own `potential_scale`, even on a
failed row. A coverage is an amount per reference site, not necessarily a fraction
of one site pool. Reservoir production is signed (negative for net consumption).

To plot the completed `adsorption-che-grid` example above, change only its page:

```json
{"page":{"limit":4,"plot":{"axis":"potential_v","metric":"coverage","species":"H*"}}}
```

Alternatively use `axis="ph"` or `"temperature_k"`, or
`metric="reservoir_production_per_site_s"` with `species="H2"`.
For directional release use `metric="reservoir_formation_per_site_s"`:
each step contributes its positive reservoir stoichiometric coefficient times
forward flux, or its negative coefficient's magnitude times reverse flux.
An unchanged spectator contributes zero. At equilibrium the gross rate may
be large while the net rate is zero. Neither is a cumulative yield. Read
`flux_resolution_per_site_s` alongside net rates; this numerical floor is not
an experimental error bar. For a film it is the local reaction flux, not
a measured effluent rate.

The opt-in scatter plot separates fixed conditions and activity cases, without
joining across failures. `plot.omitted_indices` identifies missing points. Inspect
the corresponding rows for solver failures and `steady_window`. An absent axis or
no eligible values returns `plot.status="unavailable"` without discarding the table.
The title counts displayed points against the **entire** grid. Inspect
`next_cursor` before treating a page as the full study. Switching plot options
does not change the grid or its cursor.

Discover `visualization_scientific_plot` on `visualization`. Via
`chem_compute_call_tool`, pass `project_root` and `plot.document` as `document`
to `operation="validate"`; compare `figure_identity`. Use `operation="save"`
with that document and a new relative `path` such as `coverage.plot.json`.
Then use `operation="export"` with the same path, a new `output_stem` and
`formats=["svg"]`. Check the returned artifact hash. Keep the editable document:
its point sources include the condition index, physical settings and status, and
the dataset source identifies the grid. A picture alone does not establish a steady state.

### Report a saved sweep without running the solver again · 复用已保存的动力学覆盖度扫描

A read-only page marked `kinetic_evidence:legacy_recording_resend_empty_changes`
is historical evidence, not a fresh check. Before using it for a new analysis,
send the same batch identifiers and `since_token` with `changes_only:true` and
`changes:[]` **instead of** `snapshot_page`. This one-time review may rerun
open predictions or sweep pages missing reference, flux or sensitivity evidence
and dependent jobs whose parent digests change. Independent successful solves
remain reusable. Check any blocked rows and use the **returned token** for the
report; the original snapshot stays readable. No blanket `refresh:true` needed.

For just the selection schema, send `{"task":{"task_family":"bridge_batch","schema":"kinetic_sweep"}}`
to `chem_compute_campaign_plan_followups`. This describes `snapshot_page.inspect.kinetic_sweep`
only, **not** a new simulation. For a recorded example use its `schema_call` directly;
follow `schema_path` from the root of the returned template to validate that selection.
No project or snapshot identifier is needed to read the schema.

Store the pages as separate `microkinetics` items of one persistent
`bridge_batch`. For example, give the same complete network and grid to
`part-a`, `part-b` and `part-c` with page offsets 0, 2, 4 and limit 2.
Keep the returned `snapshot_token`. Do **not** resend the network or copy
predictions to assemble a curve. Reuse the exact project, source and batch
identifiers and substitute that token for `since_token` below.

**Recorded:** Use a matching saved batch, snapshot token and recorded page IDs.

```json mcp=chem_compute_campaign_plan_followups case=recorded-sweep
{"task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"curve",
  "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
  "snapshot_page":{"inspect":{"task_id":"part-a","kinetic_sweep":{
    "task_prefix":"part-","axis":"potential_v","species":"H*","metric":"coverage"
  }}}}}
```

### 多个催化剂在同一批条件下比较产物选择性

**Recorded:** 替换同一快照的标识、产物和电位标尺。主任务只带自己的续页；其它催化剂在 candidate_pages 各列自己的续页。用 columns 解码各任务的 rows，同时核对 context、condition 和 source_sha256。

```json mcp=chem_compute_campaign_plan_followups case=recorded-candidate-pages
{"task":{"task_family":"bridge_batch","project_id":"kinetics","batch_ref":"candidates",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"alpha-0","kinetic_sweep":{
   "page_ids":["alpha-4"],"candidate_pages":{"beta-0":[],"gamma-0":[]},
   "axis":"potential_v","potential_scale":"RHE","metric":"net_product_selectivity",
   "products":["H2","C2H6"],"species":"H2"
 }}}}}
```

Decode `kinetic_sweep.candidates[task_id].rows` using `columns`.
Use both zero-based references: candidate `context` indexes `contexts`
(feed, time, reference, denominator); row `condition` indexes `conditions`
(actual scan controls and native scale). Reservoir overrides apply to the
recorded baseline. The same row position or voltage alone does not align
models. Check the model inputs when a context is unresolved; no ranking,
steady state or physical equivalence is inferred. Null values include a
reason. For a selected candidate, omit `candidate_pages` and use its own
task and page IDs to retrieve original controls, plot or export.
The compact read also supports coverage, net production and gross formation.

**每参考位分子数与位点占比 / site-pool accounting.** Here `coverage` is a
species amount per reference site, not generally a fraction of a specific
site type. Inspect `kinetic_sweep_options.metrics.site_fraction.species_by_pool`
for supported names. For one pool replace `"metric":"coverage"` with
`"metric":"site_fraction","site_pool":"M"` in the example. Use the same
selection for `page.plot` or the recorded CSV/plot below. For example, if
a species uses two M sites and one X, capacities are 4 M and 1 X per
reference site, and the amount is 0.7, its fractions are 0.35 (M) and
0.70 (X). Do not sum across pools. A named vacancy can be selected just
like an adsorbate; its fraction is vacant, not adsorbate-covered.
`pool_contributions` includes vacancies. Their sum `pool_amount` minus
`pool_capacity` is `pool_residual`, in sites per reference site. Missing
participants or a failed balance leave the fraction blank; no clipping or
renormalization. Site closure alone proves neither elemental closure nor
steady state.

The anchor `task_id` selects the grid. Instead of a common prefix, use
`page_ids:["part-b","part-c"]` for an explicit selection. With neither,
only the anchor is read. Inspect `kinetic_sweep.status`, `excluded_pages`,
and the inclusive grid-index ranges in `source_ranges` and `missing_ranges`.
Equal overlaps count once. Conflicting observations, failed points and pages
from other grids, references or parents do not contribute. Series minima and
maxima describe recorded points only; they do not estimate a continuous optimum.

To retrieve just one quantity across the grid set `include_table:true` or
`include_plot:true` or both inside `kinetic_sweep`. The table is in grid order,
with null values and reasons for failed rows; absent indices remain absent.
Use the editable `plot.document` as above. For a CHE scan, set
`potential_scale:"RHE"` or `"SHE"` for display. Conversion uses the **point's**
temperature and pH and retains the native voltage and scale. This changes
neither the modeled flux nor the reservoir reference. Do not merge distinct
grid hashes by relabeling their voltage axes. Keep the snapshot token with
the output so each point can be looked up in its source task.

### Review a saved scan · 复用已保存的扫描网络补算势垒局部敏感性

Read `snapshot_page.inspect.kinetic_sweep` first. If the requested control
is already present, read it without another solve. If it says
`steady_review_not_recorded`, the following **new calculation** uses the
stored open network and its exact page. Add this change to the same
`bridge_batch` using its latest `since_token`, a new child ID and the
original `system_ref` if any. Replace the grid hash with the parent's
`grid_sha256`. Match your product, independent starting populations,
coverage tolerance and symmetric shift in eV. This example uses the
synthetic branch network from the product-control fixture.

**Fragment:** 补算会调用求解器。替换门控、任务、网格摘要及参数；不要手填新势垒。

```json mcp=chem_compute_campaign_plan_followups case=stored-local-control
{"task":{"changes":[{"task_id":"control","task_family":"microkinetics",
  "depends_on":["branch"],"gate_status":"REPLACE_WITH_REVIEWED_GATE",
  "barrier_from_task":{"task_id":"branch","grid_sha256":"REPLACE_WITH_PARENT_GRID_SHA256"},
  "handoff":{"model":"open","steady_review":{"initials":[{"*":0,"X*":1}],
   "coverage_tolerance":1e-7,"product":"B","products":["B","C"],"step_ev":1e-5}}
}]}}
```

Use the returned token to inspect the **child** with the same `kinetic_sweep`
selection. Check `control_source` against the original page. No other
barrier or temperature is substituted. Each condition is resolved before
perturbing its TS; the local response does not extrapolate across temperatures
or establish the rate-determining mechanism. A near-zero net product rate,
failed perturbation or unresolved steady review is not a zero derivative.

For a paginated scan, submit one reviewed child per saved parent page,
then put the other **child IDs** in `kinetic_sweep.page_ids`. Use
`include_table:true` or CSV to see each row's `control_source` (original
task and digest). A different upstream basis, grid or perturbation is
listed in `excluded_pages`, never silently treated as another condition.

For new solves, check `control_probe` in each selected row or its CSV.
`baseline_net_per_site_s`, `lowered_net_per_site_s` and
`raised_net_per_site_s` are signed target production rates at the first
reviewed start. The paired shift changes both directional reference
barriers by the same amount, keeping state energies fixed. Inspect both
starts and `perturbation_failure` before interpreting. For a resolved DRC,
multiply ln(lowered rate / raised rate) by kBT/(2 × `step_ev`) with kBT
in eV. For DSC use the corresponding net molar fractions within
`control_probe.products` instead of rates. Never reconstruct absent
samples from older snapshots or take the logarithm of a nonpositive flow.

### Compare a barrier hypothesis · 对照两套已存模型的势垒变化

For a second set of **already solved** pages in the same snapshot, add
`"barrier_variant":{"task_id":"trial-a","page_ids":["trial-b"]}`
to `kinetic_sweep`. Keep the baseline page selection separate. This tests
changes to explicit standard forward barriers on an otherwise identical
isothermal model, not a temperature table or tabulated potential response.
Check `barrier_contrast.barriers_ev` and both source identifiers. The
compact largest absolute change is a sampled point, not a derivative or
significance test. Values and figure show **variant minus baseline**;
the table retains both predicted endpoints. Missing, failed or ambiguous
matches are not zeros. Matching uses the native potential, pH, temperature
and explicit activity overrides, never the row number. Use `include_table`
to inspect unmatched controls or export the same selection as CSV.

To calculate a **new hypothesis** without copying the network, submit a
new child in `changes` against the saved batch. First read the exact
`kinetic_sweep.grid_sha256` of its parent. Keep any `system_ref`, use a
separate task ID and supply the child's actual gate. Use **absolute**
forward barriers in eV, not increments. The parent remains unchanged.

**Fragment:** 等温动力学假设：替换父任务、扫描摘要、TS、假设依据并独立审核门控。

```json mcp=chem_compute_campaign_plan_followups case=barrier-hypothesis
{"task":{"changes":[{"task_id":"trial-a","task_family":"microkinetics",
  "gate_status":"REPLACE_WITH_REVIEWED_GATE","depends_on":["part-a"],
  "handoff":{"model":"open"},
  "barrier_from_task":{"task_id":"part-a","grid_sha256":"REPLACE_WITH_PARENT_GRID_SHA256",
    "hypothesis_ref":"synthetic sensitivity case","forward_barriers_ev":{"tsC":0.68}}
}]}}
```

Only the chosen page is solved. Omit the grid, plot, reference energies and
other barriers; they are not overrides. Do not replace NEB-derived barriers.
Use the returned token with `barrier_variant:{"task_id":"trial-a"}` on the
same parent. To reverse the sign, exchange the selected pages. Two
hypotheses can also be compared when they share the identical parent
page and digest. Compare each such pair of linked pages separately; use
`page_ids` only for pages sharing the same upstream evidence.

### Save the editable figure and spreadsheet without copying data · 将扫描覆盖度导出 CSV

To check recorded names before choosing a quantity, start with only
`"snapshot_page":{"inspect":{"task_id":"part-a"}}` in the same batch.
Read `kinetic_sweep_options` for this **one saved page**: sampled axes,
native voltage scale if known, exact metric names, units and example species.
A constant axis is not a sweep on this page. Species lists are bounded;
`species_count` gives the full count. Check another page when all points
failed. Net production and gross formation are distinct. No derived
selectivity or unrecorded release rates are inferred from coverages.

For the example above replace the project path, batch identity and token
below with the same ones used for inspection. This is a local file write.

**Recorded:** Use the active project, output path, saved batch and snapshot token.

```json mcp=visualization_scientific_plot case=recorded-coverage-csv
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{
  "operation":"from_kinetic_sweep","project_root":"/path/to/project","path":"coverage.csv","format":"csv",
  "task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"curve","source_ref":"synthetic",
    "changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
    "snapshot_page":{"inspect":{"task_id":"part-a","kinetic_sweep":{
      "task_prefix":"part-","axis":"potential_v","metric":"coverage","species":"H*","potential_scale":"RHE"
    }}}}
}}
```

On the same project, reuse the exact `task` object from `recorded-sweep`
above (including `since_token`, **not** the returned points). Discover
`visualization_scientific_plot` on `visualization` and call it through
`chem_compute_call_tool` with these arguments:

1. `operation:"from_kinetic_sweep"`, the active `project_root`, that `task`,
   and `path:"coverage.plot.json"`. This saves the normal editable plot;
   no `include_plot` or `document` is needed. Use the same path with the
   original `load`, `preview` or `export` operations, e.g. `operation:"export"`
   with `output_stem:"coverage"` and `formats:["svg"]`.
2. Reuse step 1 with `format:"csv"` and `path:"coverage.csv"`. Read
   `index`, `temperature_k`, `potential_v`, `potential_scale`, `ph`, `value`
   and `value_unit` in a spreadsheet. When converting voltage labels the
   native columns preserve the original reading. A selectivity export also
   separates the selected product's net and gross rates, the denominator
   and its units, numerical leader status and the full split as JSON.

Check both file hashes and `kinetic_sweep.status` in the save receipts.
`partial` means a subset: absent indices are not interpolated, failed rows
have empty values and reasons, and excluded sources are listed in the
receipt. Keep the receipt with the files. No solver is invoked. A missing
snapshot or an entirely unavailable selection does not replace an artifact.
Use new paths unless deliberately revising with `base_sha256`.

### Which product leads? · 电位扫描后比较产物选择性：哪种产物占优？

If you already have the batch, inspect a saved page by task ID first.
`metrics.net_product_selectivity` appears when at least one reviewed
molar split can be read with the recorded product set. Choose `species`
from its list, leaving `products` absent to retain **all** reviewed
products even when the preview is truncated. This says nothing about
unseen pages, gross rates, or current. A missing preview does not
exclude a separate explicit projection of the measured net rates.

Use the signed H* table and `adsorption-che-grid` network above. At 300 K,
try `potentials_v:[-0.08,0,0.08,0.4]` vs SHE at `ph_values:[0,2]`.
Keep the model's ±0.25 V range: the last two conditions are deliberate
failed points. Store offsets 0 and 4 (limit 4) in one batch as `voltage-0`
and `voltage-4`, both referring to the same signed parent. Keep
`steady_review.products` and the second initial coverage. For endpoint
comparison without perturbation controls, omit both `product` and
`step_ev` from the review. Substitute the resulting token here:

**Recorded:** 复用分流结果，核对净产率与生成通量；按实际项目替换批次、快照、页名及目标产物。

```json mcp=chem_compute_campaign_plan_followups case=recorded-product-split
{"task":{"task_family":"bridge_batch","project_id":"kinetics","batch_ref":"sinks",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"voltage-0","kinetic_sweep":{
   "task_prefix":"voltage-","axis":"potential_v","metric":"net_product_selectivity",
   "species":"H2","include_table":true,"include_plot":true
 }}}}}
```

At pH 0, H₂'s net molar share is about 0.646, 0.394 and 0.520 at the
three usable voltages. The largest computed product therefore changes
H₂ → C₂H₆ → H₂. This is a comparison at sampled points, not a fitted
crossover potential. Check `table[].split` for **all** products' rates and
fractions, ties, numerical resolution and endpoint evidence. The figure
shows the named product by default. For a new sweep, the same
`axis`, `metric` and `species` also work directly in `page.plot`.

**同图比较主副产物随温度或电位的切换** · Add `"overlay_products":true`
to the recorded `kinetic_sweep` above. Each listed product has separate
markers per fixed condition, with no interpolation. Use `potential_scale:"RHE"`
only with recorded potential, scale and pH; each row uses its own temperature.
The same task passed to `visualization_scientific_plot` with
`operation:"from_kinetic_sweep"` saves an editable plot or, with
`format:"csv"`, a numeric `fraction:<product>` column for each product.
For a `barrier_variant`, the overlay shows absolute shares at matched points
only, labelled baseline and variant. CSV retains unmatched rows and both
`baseline_fraction:<product>` and `variant_fraction:<product>`; the selected
`value` remains **variant minus baseline**. Neither a product split nor
a change of leader identifies the microscopic mechanism.

- The denominator is the sum of listed **net** molar rates, not gross
  formation, transient cumulative yield or total current. It uses
  `steady_review.products` unless you name a different `products` list.
  Negative net products or an unresolved denominator leave a gap, not zero.
  Read `omitted_reasons` and `individually_unresolved` before interpreting a trend.
  A unique `leader` requires its rate minus its numerical floor to exceed
  every other rate plus its floor. An exact tie, missing floors or unresolved
  ordering keeps the numerical fractions without assigning a unique leader.
  This checks numerical separation, not statistical significance.
- For an explicit electron-equivalent comparison supply, for example,
  `electron_equivalents:{"H2":2,"C2H6":2}` for the stated ethylene feed.
  Each net rate and its numerical resolution are weighted before normalization.
  Use overall stoichiometry from the actual feed, **not** the electron count of
  the final elementary step. This is a share among listed products, not
  experimental Faradaic efficiency. No charge closure is assumed.
- Compare `sampled_endpoints_support_count` with each series' point count.
  Unreviewed transient fractions can be plotted but do not prove steady state.
  For the original molar basis, available `selectivity_sigma` values describe
  local barrier uncertainty only. Do not transfer them to a changed denominator,
  infer independent errors between conditions, or take a ranking as proof of
  mechanism or a statistically resolved difference.

**Compare two points without assuming independent errors.** Add
`"compare":{"from_index":0,"to_index":2}` to `kinetic_sweep` above. At
fixed pH 0 this reports H₂'s change from −0.08 to 0 V as −25.105 percentage
points, not −25.105 percent relative to the first point. Different fixed
conditions or a failed endpoint leave this comparison unavailable without
losing the other rows. Choose the relevant `axis` first.
With `from_kinetic_sweep`, check `kinetic_sweep.comparison` on the save receipt
or `datasets[0].source.analysis_input_identity.comparison` on reopening.
CSV marks both endpoints, with the difference (to minus from) and available
uncertainty in percentage points on the destination row only. A saved plot
can still have `comparison_status=unavailable` in the table; check `comparison_reason`.

Only if a common additive error in each transition-state barrier is a
justified model for **both** endpoints, request
`"compare":{"from_index":0,"to_index":2,"barrier_errors":"shared_additive_offsets"}`.
The original steady review must include `product`, `products`, `step_ev`
and a justified `barrier_covariance_ev2` in step order. The report uses
the difference of the two signed molar-fraction gradients with that same
covariance. Identical sensitivities cancel. Read `sigma_percentage_points`
as a first-order propagated uncertainty at fixed state energies, not a
confidence interval. Missing covariance, unrecorded gradients or a changed
basis retain the change but not a fabricated uncertainty; see
`comparison.uncertainty_status`.

### Control and condition grids

For **degree of rate control (DRC)** and **degree of selectivity control (DSC)**,
use [the runnable two-product benchmark](product-control.md).
A saved sweep's `kinetic_sweep_options.metrics` lists up to 12 observed
`species` and `transition_state` pairs per control metric. Use that pair
with `degree_of_rate_control` or `degree_of_selectivity_control` in
`kinetic_sweep` or `page.plot`. No product reweighting. Neither control
is a thermodynamic limiting step or a proof of steady-state uniqueness.

Supply `steady_review` alongside `condition_sweep` to run a stationary product control analysis at each condition. Each point applies its own physical condition before perturbing the transition states. Page costs increase with the number of starting states and perturbed steps. The summary retains the controls and failure states. Request a full row to inspect its initial states, convergence and propagated covariance. Complete this example with the CHE convention, the adsorption step and two reversible release channels for the declared products. A failed condition retains its index and reason. If correcting that condition changes the grid, omit the old cursor and query the affected index in the new grid.

**Fragment:** Requires the CHE convention, adsorption and both release channels.

```json mcp=chem_compute_campaign_plan_followups case=electrochemical-control-sweep
{
  "task": {
    "task_id": "synthetic-control-sweep", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open", "condition_sweep": {"potentials_v": [-0.06, 1.0, 0.05], "ph_values": [1.0]},
      "page": {"limit": 2},
      "steady_review": {
        "initials": [{"*": 0.0, "H*": 1.0}], "coverage_tolerance": 1e-7,
        "product": "B", "products": ["B", "C"], "step_ev": 1e-5
      }
    }
  }
}
```

**Fragment:** Requires a matching open network with the CO reservoir.

```json mcp=chem_compute_campaign_plan_followups case=reservoir-grid
{
  "task": {
    "task_id": "synthetic-feed-sweep", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "condition_sweep": {
        "reservoir_cases": [
          {"id": "lean", "activities": {"CO": 0.5}, "evidence": "relative to fixture standard"},
          {"id": "rich", "activities": {"CO": 3.0}, "evidence": "relative to fixture standard"}
        ]
      },
      "page": {"limit": 1}
    }
  }
}
```

**Fragment:** Requires the corresponding CHE network and reference conditions.

```json mcp=chem_compute_campaign_plan_followups case=electrochemical-grid
{
  "task": {
    "task_id": "che-grid-fixture", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "condition_sweep": {"potentials_v": [-0.06, 0.0, 0.08], "ph_values": [0.0, 2.0]},
      "page": {"limit": 2}
    }
  }
}
```

### Potential-response fragments · 恒电位核验与电位响应

A caller-supplied grand-free-energy grid supports interpolation on its declared potential reference. Set `potential_response.require_verified_constant_potential=true` when independently verified constant-potential barriers are required. The grid alone leaves that requirement blocked.

**Fragment:** 恒电位核验：仅合入已有 potential_response；用户能量表不能证明恒电位势垒，打开此开关应阻断。

```json mcp=chem_compute_campaign_plan_followups case=require-constant-potential
{"task": {"handoff": {"potential_response": {"require_verified_constant_potential": true}}}}
```

Supply the species, reservoirs and reaction steps for the energy table when using this potential-response fragment. The stated potential scale and standard state must match the energy data.

**Fragment:** Open network required. For a complete spatial fixture see `spatial_fixed_potential` above.

```json mcp=chem_compute_campaign_plan_followups case=potential-interpolation-review
{
  "task": {
    "task_id": "potential-response-fixture", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open",
      "potential_response": {
        "model": "linear_grand_free_energy_interpolation",
        "potential_v": 0.5, "reference_potential_v": 0.0, "potential_scale": "SHE",
        "temperature_k": 300.0, "method_profile": "test", "reference_state": "fixture-1bar",
        "points": [
          {"potential_v": 0.0, "surface_ev": {"*": 0.0, "CO*": 0.0, "N2*": 0.0},
           "transition_ev": {"tsC": 0.76, "tsN": 0.76}, "evidence": "synthetic at zero V"},
          {"potential_v": 1.0, "surface_ev": {"*": 0.0, "CO*": 0.08, "N2*": 0.0},
           "transition_ev": {"tsC": 0.86, "tsN": 0.76}, "evidence": "synthetic at one V"}
        ]
      }
    }
  }
}
```

### Molecular conformer ensemble

Use `molecular_thermal.conformer_ensemble=true` to transfer a complete stationary conformer ensemble onto the explicitly aligned electronic energy of one source conformer. Supply the producer report (or its molecular batch dependency), the matching temperature case, the required environment and the anchor SHA-256. When several source conformers use the same file digest, add the producer's `segment_index` to identify the anchor. The members need distinct verified stationary identities, a common charge, multiplicity and electronic method, and matching mapped isotope identity where present. Inspect `isotope_evidence_status` before using the result for isotope-specific predictions. The ensemble Gibbs contribution relative to the anchor is reported separately. Declare a repeated conformer's multiplicity through its degeneracy in the producer input. Independent H/S evidence remains required for those quantities. Rebind to a matching producer case when the temperature changes.

```json mcp=chem_compute_campaign_plan_followups case=molecular-conformer-reservoir
{
  "task": {
    "task_id": "molecular-ensemble-condition", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "molecular_thermal": {
        "conformer_ensemble": true, "species": "reactant", "formula": "CHO",
        "required_environment": "gas", "method_profile": "test",
        "aligned_electronic_ev": -0.2, "alignment_ref": "synthetic matched electronic energy"
      }
    }
  }
}
```

For this synthetic two-pool example at 300 K the slow coverage x obeys
`dx/dt = -(x-0.04)(x-0.22)(x-0.60)` in s⁻¹. The second pool relaxes much faster.
Check `steady_review.starts` for three roots in the same conservation class, with
an unstable middle root and attracting outer roots. An unbalanced starting pool
must be corrected before repeating the comparison.

```json mcp=chem_compute_campaign_plan_followups case=stiff-steady-review
{
  "task": {
    "task_id": "stiff-review", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "open", "pools": {"M": 1.0, "fast": 1.0}, "time_s": 300.0,
      "residual_tolerance_s_inv": 1e-8,
      "initial": {"*": 1.0, "X*": 0.0, "F": 1.0, "FX": 0.0},
      "species": {
        "*":{"formula":"","sites":{"M":1},"charge":0,"g_ev":0,"evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        "X*":{"formula":"CO","sites":{"M":1},"charge":0,"g_ev":0,"evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        "F":{"formula":"","sites":{"fast":1},"charge":0,"g_ev":0,"evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        "FX":{"formula":"CO","sites":{"fast":1},"charge":0,"g_ev":0,"evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        "A":{"formula":"CO","sites":{},"activity":6.142857142857142,"charge":0,"g_ev":0,"evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        "B":{"formula":"CO","sites":{},"activity":0.033099297893681046,"charge":0,"g_ev":0,"evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"}
      },
      "steps": [
        {"ts":"autocatalysis","reactants":{"A":1,"*":1,"X*":2},"products":{"X*":3},"forward_barrier_ev":0.8125250737426135,"imaginary_modes":1,"connectivity_evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        {"ts":"background","reactants":{"B":1,"*":1},"products":{"X*":1},"forward_barrier_ev":0.8091506927755531,"imaginary_modes":1,"connectivity_evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"},
        {"ts":"fast","reactants":{"B":1,"F":1},"products":{"FX":1},"forward_barrier_ev":0.3270928785094288,"imaginary_modes":1,"connectivity_evidence":"synthetic","temperature_k":300,"unit":"eV","reference_state":"fixture-1bar","method_profile":"test"}
      ],
      "steady_review": {
        "initials": [
          {"*": 0.78, "X*": 0.22, "F": 1.0, "FX": 0.0},
          {"*": 0.1, "X*": 0.9, "F": 1.0, "FX": 0.0}
        ],
        "coverage_tolerance": 1e-5
      }
    }
  }
}
```

### Fit a time series · 从项目 CSV 读取测量表拟合动力学

Discover the fit document by calling `chem_compute_campaign_plan_followups` directly with `{"task":{"task_family":"microkinetics","schema":"fit_kinetics"}}`. The following synthetic example fits one transition-state shift using two transient coverages with specified correlated errors. It uses a 1 bar standard state, a unit reservoir activity and one site per reference site. The supplied observation times are in seconds and the energy inputs are in eV.

For ideal-solution reservoirs, full fit receipts retain the input concentration, standard concentration (mol L⁻¹), and conversion evidence under `input_conditions[].reservoirs`. Use these fields when recreating the activity for a follow-up condition.

```json mcp=chem_compute_campaign_plan_followups case=correlated_adsorption
{
  "task": {
    "task_id": "synthetic-adsorption-fit", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "model": "fit_kinetics", "max_forward_solves": 1,
      "document": {
        "parameters": [{"id":"barrier","kind":"transition_state_shift","targets":["ads"],"lower_ev":-0.04,"upper_ev":0.04,"initial_ev":0.01}],
        "conditions": [{
          "id":"unit-activity","group":"unit-activity","partition":"training",
          "source":{"kind":"synthetic","ref":"two-state analytical adsorption"},
          "network":{
            "model":"open","pools":{"M":1.0},"initial":{"*":1.0,"X*":0.0},"time_s":1.0,"residual_tolerance_s_inv":1e-8,
            "species":{
              "*":{"formula":"","sites":{"M":1},"charge":0,"g_ev":0.0,"evidence":"synthetic vacancy","unit":"eV","temperature_k":300.0,"method_profile":"synthetic-TST","reference_state":"1 bar"},
              "X*":{"formula":"CO","sites":{"M":1},"charge":0,"g_ev":0.0,"evidence":"synthetic adsorbate","unit":"eV","temperature_k":300.0,"method_profile":"synthetic-TST","reference_state":"1 bar"},
              "CO":{"formula":"CO","sites":{},"activity":1.0,"charge":0,"g_ev":0.0,"evidence":"synthetic reservoir","unit":"eV","temperature_k":300.0,"method_profile":"synthetic-TST","reference_state":"1 bar"}
            },
            "steps":[{"ts":"ads","reactants":{"CO":1,"*":1},"products":{"X*":1},"forward_barrier_ev":0.77,"imaginary_modes":1,"connectivity_evidence":"synthetic channel","unit":"eV","temperature_k":300.0,"method_profile":"synthetic-TST","reference_state":"1 bar"}]
          },
          "observation_correlation":[[1.0,0.5],[0.5,1.0]],
          "observations":[
            {"id":"early","observable":{"kind":"coverage","species":"X*","unit":"amount_per_reference_site"},"time":{"mode":"instantaneous","end_s":0.25},"value":0.15208507929498472,"noise":{"model":"gaussian","sigma":0.005}},
            {"id":"late","observable":{"kind":"coverage","species":"X*","unit":"amount_per_reference_site"},"time":{"mode":"instantaneous","end_s":1.0},"value":0.3827852665421718,"noise":{"model":"gaussian","sigma":0.005}}
          ]
        }],
        "settings":{
          "starts":1,"holdout_intervals":true,
          "profiles":[{"parameter":"barrier","values_ev":[-0.04,0.04],"refinement_steps":3}],
          "experiment_design":{
            "observation_time_s":{"lower":0.1,"upper":2.0},
            "portfolio":{"cost_budget":2.0,"max_conditions":2,"max_combinations":10,
                         "cross_candidate_correlation":[[1.0,0.5,0.2,0.0],[0.5,1.0,0.0,0.0],[0.2,0.0,1.0,0.5],[0.0,0.0,0.5,1.0]]},
            "candidates":[{"id":"longer","training_template":"unit-activity","observation_times_s":{"late":1.5},
                           "measurement_sigmas":{"late":0.005},"correlation":[[1.0,0.5],[0.5,1.0]]},
                          {"id":"early-shift","training_template":"unit-activity","observation_times_s":{"early":0.45}}]
          }
        },
        "output":{"detail":"full","include_checkpoint":true}
      }
    }
  }
}
```

**Use an existing sheet instead of copying observations.** For the same
synthetic example put this UTF-8 CSV in the active project, remove only
`document.conditions[0].observations`, and add `observation_table` next
to `document` in `task.handoff`. Keep the condition's source, group,
partition, correlation matrix and kinetic network. This is an input fragment,
not a separate solver or a complete call.

```csv
run,id,channel,end_s,measured,sigma
unit-activity,early,X,0.25,0.15208507929498472,0.005
unit-activity,late,X,1.0,0.3827852665421718,0.005
```

```json
{"observation_table":{"path":"observations.csv",
 "columns":{"condition_id":"run","value":"measured"},
 "channels":{"X":{"mode":"instantaneous","noise_model":"gaussian",
   "observable":{"kind":"coverage","species":"X*","unit":"amount_per_reference_site"}}}}}
```

The `schema=fit_kinetics` reply also has `observation_table_schema`.
Map only renamed columns. Within each condition rows keep their file order
for the error correlation matrix; do not assume sequential samples are
independent. Use `start_s` as well for `window_mean` of a supported flux,
TOF or selectivity. Supply `sigma` per independent replicate, in reported
units (or natural-log space for `log_gaussian`); optional `repeats` is the
count averaged. An optional `unit` column must match the channel or its
explicit `conversion.unit`. Never relabel a percentage as a fraction.

The reader binds the file SHA-256 automatically; pin `observation_table.sha256`
when an exact revision is required. In a persistent batch the expanded
observations are archived. Reopen with the same token; `observation_table.current_source`
compares current bytes with the archived hash (`matched`, `changed` or
`unavailable`). A match is **not** experimental verification. Changed
files do not silently replace old observations. Submit the new table as an
explicit change to refit. Each observation's `csv_record.record` counts
data records from one after the header. Re-submitting expanded fit inputs
with those bindings compares each observation to its source record. For
a new measurement revision update the sheet and submit its mapping, not
edited values with the old source metadata.

### Local response to a fitted parameter · 已保存拟合参数的局部灵敏度

Check `kinetic_fit_options.parameter_ids` and `conditions` first. Select
one condition and the parameter ID (not a transition-state name).
A single shift can target **several** steps. Use the original batch scope;
this inspection reads an existing fit without integration or refitting.

**Recorded:** Replace the snapshot token and IDs with those of the saved fit.

```json mcp=chem_compute_campaign_plan_followups case=recorded-fit-sensitivity
{"task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"fit-audit",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"fit","kinetic_fit":{
   "condition_id":"low","parameter_id":"exit_ts","offset":0,"limit":12
 }}}}}
```

Read `parameter.kind`, `targets`, `value_ev`, bounds and the recorded
stability diagnostics. Each available row's `parameter_response.value_per_ev`
is the signed derivative at the fitted point with other parameters fixed.
Its target is the prediction in the reported unit for Gaussian errors,
or **ln(prediction)** for log-Gaussian errors; the parameter is linear
in eV in both cases. Training values undo the full condition's correlation
whitening and repeat-adjusted standardization before pagination. Holdout
values require a separately saved prediction gradient from
`settings.holdout_intervals`; never substitute a training row with the
same observation ID. Unavailable is not zero. This is not a causal
contribution, rate control, a uniqueness test or evidence for extrapolation.

### Reopen the residuals · 检查拟合残差、整组留出与独立保留集

For a converged `fit_kinetics` saved with `output.detail="full"` inside
`bridge_batch`, inspect the task ID alone for `kinetic_fit_options`.
Use `kinetic_fit` without a condition to page condition IDs, or select
one to page observations. Offset starts at 0; follow `next_offset`.
Use the original batch identifiers and snapshot token, not solver inputs.

```json mcp=chem_compute_campaign_plan_followups case=recorded-fit-residuals
{"task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"fit-audit",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"fit","kinetic_fit":{
   "condition_id":"low","include_plot":true,"offset":0,"limit":12
 }}}}}
```

Read `kinetic_fit.rows` and the editable `kinetic_fit.plot.document`.
`residual_in_reported_unit` is prediction minus observation after conversion.
The plot uses `weighted_residual`: divide the signed error in the specified
noise model (natural log for log-Gaussian) by the effective standard error.
This is **before** decorrelation; the score uses `whitened_residual` in the
recorded block order, not independent evidence per point. The plotted
one-based index follows the condition's original observation order.
`omitted_group` is a separate refit without this training group, not the
independent holdout. See partition and actual source kind; synthetic data
are not experimental validation. The reported condition metrics cover the
whole condition, not just this page. Missing fits and summary-only records
are not reconstructed; unresolved measurements do not become zero scores.

On `partial`, resume using `required_followups[0].checkpoint` as `task.handoff.checkpoint` and a sufficient forward-solve budget for the next call. Keep the document and runtime identity matched. Completed integrations and deterministic rejections in the active work unit survive the pause. A completed checkpoint can be reopened with a different `output.detail`. On `BLOCK`, inspect `caveats` for invalid or missing input. A changed model, observation or incompatible checkpoint calls for a fresh fit and validation. Each fit condition can use the finite-layer and quadratic interaction models. The fit optimizes the declared species and saddle energy shifts. Layer and interaction coefficients are condition inputs with their own evidence.

To retain a bounded collection of integrations, set `output.forward_cache_entries` and request a checkpoint. For a revised fit, `output.reuse_forward_cache_only=true` reuses matching solver inputs and starts a new optimizer run. The cache requires a matching runtime and checksum. Clear the cache-only flag when resuming the revised fit's checkpoint. Compare `forward_solves` and `reused_forward_solves` to audit reuse.

With `settings.sample_replay.require_training_marginal_support=true`, check each requested
observation end time against the range of all training end times. Training at 0.25 and 1 s
supports 0.30 and 0.80 s on this axis. Including 0.01 s with 1 s withholds the condition.
Inspect `extrapolation.outside` for the first offending value per axis. An unsupported lattice
end time alone withholds only the spatial replay. Check `lattice_extrapolation` separately.
Marginal support leaves joint support and steady-state convergence untested.

For a short resume check, run `correlated_adsorption` with `handoff.max_forward_solves=2`.
Pass its complete returned checkpoint as `handoff.checkpoint` and keep the same budget.
Compare the active solves with an uninterrupted four-solve run on the same input.
Each stored solve binds the condition, trial energies and returned species values through
`solve_sha256`. Equal time grids and site balances can occur at different parameters.
On `checkpoint_solve_binding_mismatch`, recover the original checkpoint or repeat the fit
from its input. Never transplant an integration or update the checksum to repair a result.
This check detects inconsistent records. It cannot authenticate their external source.

For an updated measurement document, pass the previous v4 checkpoint and set `output.reuse_unchanged_fit_units=true`. Changes confined to holdout data preserve training work and refresh affected validation rows. Changes to `settings.sample_replay` also preserve training work. A changed lattice mapping or production window reruns the affected spatial predictions. Changes to training data require a refit and can reuse matching forward integrations. Previous holdout IDs and groups remain reserved for holdout across a chain of revisions. Compare `reused_revision_units` and `forward_solves`. If a revision pauses, pass the newly returned checkpoint with the revised document to resume pending work. If restoration reports a corrupt or incompatible checkpoint, retrieve a verified checkpoint or restart from the document. Replay applicability compares marginal ranges of the initial amounts, pool capacities, lateral and saddle-interaction coefficients and layer parameters alongside temperature, activity, potential, pH and observation time. A missing coordinate leaves its support unassessed. Check joint support and model validity separately.

For research provide independently sourced holdout groups, a consistent network and energy standard state, each condition's temperature and reservoir activity or pressure standard, and both potential references and pH for CHE. Keep the exact observation order in a symmetric positive definite `observation_correlation` with a unit diagonal. The matrix describes standardized errors in the declared linear or natural-log spaces within a condition. State the TOF denominator and sampling window. Check provenance, `independent_validation`, `sensitivity`, parameter bounds, and `profiles`. A lower objective found in a profile requires reconsidering the main fit before replay. Read pointwise coverage and complete-condition joint checks under `holdout_interval_check` as diagnostics under the declared error model. A training-only example leaves independent validation absent and scientific qualification `not_assessed`.

Use an observation's optional `conversion` to report a positive multiplicative unit conversion with a source, such as a factor of 100 to convert fractions to percent. Supply the observed value and Gaussian sigma in the reported unit, or the log-Gaussian sigma in natural-log space. Profile refinement subdivides resolved threshold brackets on both sides of the optimum. Inspect the reported attempts, failed neighbors and bound-limited edges. The identifiable combinations describe the local directions of the whitened sensitivity matrix in box-width-scaled parameter coordinates.

Use `settings.experiment_design` to compare candidate temperature, potential, pH or instantaneous observation times on a training template. Supply the allowed ranges in K, template voltage scale, pH and seconds. Candidate sigmas use the template's measurement units and error model. Correlation uses the same observation order. Check candidate failures and the per-candidate solve limit. Rank gain and the change in log determinant describe local information at the selected fit. Temperature changes retain the template's standard-state free energies, so assess that assumption before choosing an experiment. Each candidate is scored as an independent addition to training.

With `cross_validate`, inspect parameter shifts and the difference between full-fit and omitted-group prediction scores. The bias screen compares signed standardized residuals by observable across independent observation groups. A warning identifies a pattern that merits checking calibration or model discrepancy. The error report exposes residuals in reported units, error space and whitened order. With `bootstrap_starts` above one, inspect basin disagreement and failed replicate counts before comparing empirical percentiles with profile regions at matching levels. In `uncertainty`, `confidence_status="unknown"` flags sparse tails, rank or bound limitations and other unresolved evidence listed alongside any empirical percentiles.

For a budgeted portfolio, set candidate costs and `experiment_design.portfolio`. The search prioritizes augmented rank, then local information. If candidates share measurement errors, supply a joint correlation matrix in candidate and observation order with diagonal blocks matching each candidate's correlation. Inspect `search_truncated` before claiming an exhaustive result.

For a temperature model, add a transition-state shift with `entropy_reference_temperature_k` to the corresponding temperature-independent energy shift. Its fitted coefficient represents −T_ref ΔS in eV. `compare_constant_barrier` fits the nested zero-entropy model on the same training data and scores both models on the same holdouts. Inspect the temperature range, rank, entropy uncertainty and holdout intervals. A single training temperature cannot distinguish a pair of enthalpic and entropic terms with identical targets. `joint_profiles` fixes several parameters together on caller-supplied grid points and retains each failed or converged fit. The χ² threshold applies to the sampled points. Read `joint_profile_comparison` alongside group bootstrap failure counts and marginal intervals.

To propagate converged bootstrap samples, set `settings.sample_replay` with known condition IDs, a sample count limit and a holdout weighted-RMSE limit. The pooled score and each independently held-out condition must meet the limit. An unresolved replay needs revised model or holdout evidence. Inspect nonlinear empirical quantiles alongside the local intervals. Supply one lattice mapping or a list keyed by condition ID in `sample_replay.lattice`. Each mapping needs a lattice document with open-network rate rules, the site-pool mapping, the event budget and named net products. Set `independent_sample_streams` to generate separate kMC simulations even for repeated draws of an identical rate network. `lattice_uncertainty` compares distinct networks, averages repeated independent simulations within each network, and reports `conditional_simulation_estimates`. The correction for replica uncertainty requires known conditional errors and disjoint recorded seeds. Forward and lattice rankings use their separately reported observation windows. Finite-sample reversals and marginal extrapolation flags require sampling and applicability review. A partial lattice receipt contains a `resume_handoff` for the direct kMC operation.

Apply this fragment to a fit document with an existing condition `low` and independent holdout measurements. The optional `require_training_marginal_support` withholds replay outside the measured marginal ranges or where a comparison axis lacks training evidence. For mapped kMC, `lattice_extrapolation` assesses the end of the lattice trajectory against measured horizons separately. If only the lattice horizon is outside support, the forward samples remain available. Rebind to a supported time window or extend the independent measurement coverage. Marginal checks leave joint support unassessed.

For a full lattice sample result, retain `rate_context` and `effective_rates` with the source network SHA-256. Check each `rate_basis` before comparing forward and reverse rates in s⁻¹ per matching assignment. A film boundary or coverage-dependent rate needs a separately modeled spatial boundary.

When `sample_replay.lattice.document.inventory` replaces a specified reservoir,
`rate_context.reservoir_boundary` becomes `finite_inventory`. For example, a reservoir
starting at amount 1 with `amount_per_activity=2` has activity 0.5 before its first event.
Its rate table and ratio check use unit finite activity. Inspect
`replaced_reference_activities` for the original fixed feed and `inventory_model` for the
actual conversion. Compare each seed's `inventory_by_replica` at its own trajectory time
with cumulative exchange, refill and balance. A single consumption with no refill leaves
zero stock. A fit to fixed activities cannot establish support for this dynamic boundary.
Strict marginal checks mark `inventory/<name>` unassessed and retain the supported forward
prediction. For an explicitly exploratory run without that guard, keep this limitation
with the spatial results. Resume interrupted sampling from the returned `resume_handoff`.

```json mcp=chem_compute_campaign_plan_followups case=fit-bootstrap-holdout
{
  "task": {
    "handoff": {
      "model": "fit_kinetics",
      "document": {"settings": {
        "bootstrap_replicates": 4,
        "sample_replay": {
          "condition_ids": ["low"], "max_samples": 4, "max_holdout_weighted_rmse": 3.0,
          "require_training_marginal_support": true
        }
      }}
    }
  }
}
```

For forward replay use a `bridge_batch` with the fit as a dependency and the child `fit_from_task` binding the exact fit task, condition and validation error limit. The weighted RMSE limit applies to the aggregate and each independent held-out condition, using its declared measurement error model. The bridge also requires full local parameter rank with a stable finite-difference check. Inspect `validation_weighted_rmse_by_condition` before accepting the prediction. A passing synthetic validation leaves scientific qualification unassessed. Resolve the held-out discrepancy or provide suitable independent observations before replay. Spatial kMC inference additionally requires a supported site mapping, event rules and a sampling assessment.

### Control on a fitted network · 复用已验证拟合网络补算单步控制度

Do not substitute a fitted parameter derivative for a single transition
state's degree of rate control. In a gated `fit_from_task` replay, request
`handoff.steady_review` explicitly. This **does solve** from multiple
starts and shifts each TS separately at fixed fitted state energies.
The example assumes a synthetic 0.8-site pool and a distinct empty start.
Replace both IDs, the reviewed gate, validation limit, products and starts.

**Fragment:** Merge into the original batch with its snapshot token.

```json mcp=chem_compute_campaign_plan_followups case=fit-local-control
{"task":{"changes":[{"task_id":"control","task_family":"microkinetics",
 "gate_status":"REPLACE_WITH_REVIEWED_GATE","depends_on":["fit"],
 "fit_from_task":{"task_id":"fit","condition_id":"withheld","max_validation_weighted_rmse":0.001},
 "handoff":{"model":"open","steady_review":{"product":"B","step_ev":1e-5,
  "initials":[{"*":0.8,"X*":0}],"coverage_tolerance":1e-7}}}]}}
```

Check `fit_evidence.control_basis`, `model_applicability`, and
`steady_review.control_probe`. A holdout at a shorter observation time
does not validate this endpoint. The replay cannot extend the original
horizon or replace barriers. An unresolved review is not a zero
coefficient; bootstrap endpoint intervals are not control intervals.

To replay an evaluated experiment design, bind its `design_id` and set `condition_id` to its original fixed-network training template. The bridge rebuilds the evaluated candidate and checks its coordinates against the fit receipt. This is a prospective prediction under the design assumptions, with template free energies held fixed. Check `model_applicability` for marginal training support at the requested kinetic endpoint, temperature, activities and any potential coordinates. Set `require_training_marginal_support=true` to withhold a prediction when a marginal axis is out of range or unassessed. Marginal coverage leaves joint support unassessed. Candidate replay is unavailable for an MD-bound template whose activity and thermal evidence would need rebinding. With `propagate_bootstrap=true`, set `joint_outputs=true` to obtain the parameter, coverage and product-flux covariance in a named order from the same fitted draws. It is conditional on the specified design and excludes new measurement error.

```json mcp=chem_compute_campaign_plan_followups case=fit-design-forward
{
  "task": {
    "task_family": "microkinetics", "gate_status": "PASS", "depends_on": ["fit"],
    "handoff": {"model": "open"},
    "fit_from_task": {
      "task_id": "fit", "condition_id": "low", "design_id": "transient-plan",
      "max_validation_weighted_rmse": 0.0001, "propagate_bootstrap": true, "joint_outputs": true
    }
  }
}
```

Use this fragment on a spatial bootstrap reducer to keep different lattice designs separate and retain first-passage observations for tracked rules. Every design needs at least three matched parameter draws from the same fit. Use disjoint replica seeds across draws and designs at a condition. With two to eight designs, `contrast_designs` requires identical draw indices, products, time windows and MKM predictions. It reports per-site flux differences and separates known conditional simulation noise from the observed variation between paired draws. Read the per-draw hit probability, exposure and censoring before comparing designs. First-passage intervals remain conditional on the parameter draw and its production window. No pooled first-passage interval is estimated from mismatched designs or incomplete windows.

```json mcp=chem_compute_campaign_plan_followups case=spatial-bootstrap-exposure
{
  "task": {
    "spatial_bootstrap": {
      "group_by_design": true, "contrast_designs": true, "first_passage_rules": ["C_hop"],
      "competition_channels": ["forward_hop", "reverse_hop"],
      "joint_simulation_covariance": true
    }
  }
}
```

For `competition_channels`, enable the same `options.diagnostics.competition` definition on every spatial item in the comparison. Each draw retains risk set, censoring, directional event counts and cumulative incidences. Forward and reverse paths remain explicit. A diagnostic definition or window mismatch blocks the joint report even when the flux estimates share units.

With `joint_simulation_covariance=true`, use `options.detail="replicas"` for each kMC draw. The reducer estimates the covariance of the mean product flux across independent seeds within each draw. It reports between-draw parameter contributions separately for spatial flux and the paired spatial-minus-MKM difference when removing mean simulation covariance leaves a positive-semidefinite matrix within numerical tolerance. For a bounded Fieller denominator, it propagates seed and parameter contributions to selectivity via the first derivative of the ratio at the mean flux. Missing paired replica fluxes or insufficient separation from simulation noise withholds the parameter covariance.

For design contrasts with disjoint seeds, `joint_variance` retains cross-product covariance by adding the two designs' conditional seed covariance per matched draw. A missing replica flux withholds the joint contrast. When both denominators have bounded Fieller intervals, `joint_variance.selectivity` compares the designs' ratios of mean product fluxes. Its first-order covariance retains the pairing across parameter draws and reports conditional seed variability separately. Covariance rows and columns follow `products`.

For one mapped production window, read `kmc_window_selectivity.conditional_simulation_ratio_evidence` and `conditional_simulation_covariance` for the fixed-input seed uncertainty. Covariance follows the comparison's `products` order and is dimensionless. A sparse denominator can leave a point fraction with an unresolved interval and null covariance even when some events were recorded. Extend the observation window or include more independent seeds before interpreting that interval.

For an MD interface handoff, preserve the source selection and time grid. Check `temporal_weighting` when using `occupied_fraction`. If `elapsed_blocks_share_samples` is reported, retain the point estimate and withhold independent error bars. Do not convert exposure to activity without an explicit physical model.

To compare unequal-duration replicas over common support, add this fragment to a complete MD-backed open network. Choose a common window in the reported native ps coordinate and justify the maximum interval over which a snapshot may be carried forward. Every replica needs verified elapsed coordinates and valid input digests. A gap above the bound or a replica that does not cover both endpoints blocks the calculation. Check the window-specific residence and charge in `joint_exposure_observation.replicas`. Full-source block inspections retain their original windows. Kinetic uncertainty continues to require independent replicas or declared independent groups.

For delayed or differently indexed observations, optionally supply one clock offset per seed, with evidence for each origin. The native time is the requested common time plus the offset, in ps. The bridge checks each translated window against its own native coverage and reports both windows. A translated endpoint within floating-point roundoff of a sample time uses that sample time. If the native clock cannot preserve the requested durations at the given precision, re-export the time axis relative to a nearby documented origin and update the offsets before retry. A boundary entry counts as observed when the preceding sample supports the transition within the gap bound. Episodes already underway at the window start are left-censored.

To compare distinct classical MD and AIMD sources, evaluate each with the same `local_activity.support_window`, physical network and activity model. Give the open conditions and comparison item the same explicit `system_ref`. The comparison returns activity, net flux and selectivity differences with their original per-source uncertainties. Check `native_trajectory_windows` for the native ranges, seeds and digests. The difference reports shared trajectory digests and requires paired replay evidence for joint covariance. A withdrawn or blocked condition withholds the comparison.

For paired source estimates, set `local_activity.retain_paired_replays=true` on both conditions. Supply a complete cross-source correspondence between their evaluated independent groups and evidence for independence between pairs. The bridge reports the covariance of comparison minus reference and the cross-covariance under the named field order. Each pair drops one group from each source and keeps any dependence within that pair. Require at least three pairs. Shared trajectory data assigned to different independent pairs blocks the estimate. If one method has too few eligible groups or lacks valid omission estimates, the point comparison survives with the covariance withheld. Check `charge_comparability`. The joint charge column requires recomputed window charges and matching charge source and per-particle mappings on both sides. A mismatch withholds only the charge column.

```json mcp=chem_compute_campaign_plan_followups case=paired-md-aimd
{
  "task": {
    "task_id": "compare", "system_ref": "paired-interface",
    "task_family": "microkinetics", "gate_status": "PASS",
    "depends_on": ["classical", "aimd"], "handoff": {"model": "open"},
    "md_condition_comparison": {
      "reference": "classical", "comparison": "aimd",
      "pairing": {
        "independent_pairs_ref": "independent matched preparation groups",
        "pairs": [
          {"reference_seeds": [1], "comparison_seeds": [11]},
          {"reference_seeds": [2], "comparison_seeds": [12]},
          {"reference_seeds": [3], "comparison_seeds": [13]}
        ]
      }
    }
  }
}
```

```json mcp=chem_compute_campaign_plan_followups case=compare-md-aimd
{
  "task": {
    "task_id": "compare", "system_ref": "fixture",
    "task_family": "microkinetics", "gate_status": "PASS",
    "depends_on": ["md", "aimd"], "handoff": {"model": "open"},
    "md_condition_comparison": {"reference": "md", "comparison": "aimd"}
  }
}
```

```json mcp=chem_compute_campaign_plan_followups case=md-clock-alignment
{
  "task": {
    "handoff": {
      "local_activity": {
        "support_window": {
          "time_ps": [1, 6],
          "clock_offsets": [
            {"seed": 1, "native_minus_common_ps": 0, "evidence": "synthetic origin 1"},
            {"seed": 2, "native_minus_common_ps": 1, "evidence": "synthetic origin 2"}
          ]
        }
      }
    }
  }
}
```

Set `local_activity.verify_marker_molecules=true` when each marker must represent one chemically assigned molecule. Supply the upstream molecule partition, complete checked coordinates and signed atom charges for ionic markers. The bridge checks one marker per mapped molecule, elemental composition and mapped charge against the kinetic reservoir. This identifies composition and charge at the supplied topology, with molecular connectivity and isomer assignment still tied to the producer evidence. Correct the upstream molecule or species mapping on a mismatch.

For time-evolving site-cylinder exposures whose reporting boundaries fall between saved frames, set `exposure.max_sample_gap_ps` to a justified maximum interval. The solver integrates each intersecting left-held sample in physical seconds and continues the surface state across reporting boundaries. Use complete coordinates. A gap larger than the limit or a boundary outside trajectory support blocks the result. On irregular grids the frame-index correlation has no reported effective spacing. With `paired_covariance=true`, each window reports the covariance of the named concentrations, activities, co-occupancy, net reaction fluxes and production estimates. Inspect `selectivity_evidence` for unresolved total net production relative to the numerical resolution accumulated over the integrations. Selectivity enters the covariance only when each paired omission has a resolved denominator. At least three independently justified groups are required. The `solution-1M` standard state requires `standard_mol_L=1`. Gas standard states require separate activity evidence. For cross-source comparisons, bind the same verified marker identity reference across both conditions.

Adjacent spans with identical activities share an integration inside each reporting window. `solver_integrations` counts the integrations across all sites, replicas and windows. The gap check and time weights still use the original saved frames.

```json mcp=chem_compute_campaign_plan_followups case=local-exposure-gaps
{
  "task": {
    "handoff": {
      "local_activity": {
        "exposure": {
          "site_particle_ids": [1], "radius_nm": 1.5, "boundaries_ps": [1.5, 3.5, 6.5],
          "interpolation": "left_hold", "sampling_ref": "isolated irregular trajectory example",
          "max_sample_gap_ps": 2.0, "paired_covariance": true
        }
      }
    }
  }
}
```

```json mcp=chem_compute_campaign_plan_followups case=verify-marker-molecules
{"task": {"handoff": {"local_activity": {"verify_marker_molecules": true}}}}
```

For local cylinders on shifted replica clocks, supply every seed's offset in ps and its source. The observation times in each replica are the common boundaries plus that replica's offset. With `retain_window_observations`, read the realized native time window, co-occupancy residence with boundary censoring, and mean charge density in e/nm³ for each replica. The charge projection requires a complete charge mapping for the trajectory. Missing charge stays null and omits its column from the paired covariance. Charge density is an observation and activity still uses the declared concentration model.

An exit on an observed endpoint closes an episode when the available samples support it. An endpoint inside a held interval censors an episode that is still active. The kinetic integral uses elapsed time up to that endpoint in both cases. Apply this fragment to a complete local-exposure request that spans 5 ps and has coordinates on the indicated time axis.

```json mcp=chem_compute_campaign_plan_followups case=local-exposure-endpoint
{
  "task": {"handoff": {"local_activity": {"exposure": {
    "boundaries_ps": [1.0, 4.0, 6.0], "max_sample_gap_ps": 2.0,
    "retain_window_observations": true
  }}}}
}
```

```json mcp=chem_compute_campaign_plan_followups case=local-exposure-clocks
{
  "task": {"handoff": {"local_activity": {"exposure": {
    "clock_offsets": [
      {"seed": 1, "native_minus_common_ps": 0.0, "evidence": "fixture clock"},
      {"seed": 2, "native_minus_common_ps": 0.5, "evidence": "fixture delayed clock"}
    ],
    "retain_window_observations": true
  }}}}
}
```

```json mcp=chem_compute_campaign_plan_followups case=common-md-support
{
  "task": {
    "handoff": {
      "local_activity": {
        "weighting": "elapsed_time",
        "support_window": {
          "time_ps": [1.5, 6.5],
          "max_sample_gap_ps": 2.0,
          "evidence": "synthetic trajectory sampling"
        }
      }
    }
  }
}
```

## Method references and other interfaces

For a kinetic NEB handoff, keep the producer's qualification ID, image order and both electronic and harmonic energy data. When the path is supplied, the saddle must be an interior image. `rates[].neb_evidence.electronic_path_checked` records whether the discrete maximum and both electronic barriers were checked from image energies. Compact receipts without these energies leave this flag false. Check the separate harmonic profile, endpoint states and excluded imaginary mode before reversing the direction. On a mismatch, recover one consistent producer report and its spectra. A passing gate with blockers or a mismatched digest suffix cannot support a handoff.

Pass the versioned electronic report unchanged. On `neb_qualification_identity_mismatch`, retrieve the original qualification from the same source snapshot. Requalify changed data at the producer. If supplied, reaction coordinates start at zero and increase strictly in image order. Read `rates[].neb_evidence.energy_convention` for `toten` or `sigma_to_zero`. Leave the convention unknown when a compact historical report omits it.

Both `periodic_review` and the kinetic consumer recheck a supplied thermal profile. An explicit SCF failure, a zero wavenumber in a numeric saddle spectrum, or a reverse barrier inconsistent with the final minimum invalidates that profile. Recover spectra and thermal terms for the same images and temperature. A compact observation without spectra cannot establish the magnitude of the imaginary mode.

For cost attribution, replay `allocation-observations` in the [orchestration workflows](../../chem-real-compute-orchestration/references/workflows.md) through `chem_compute_campaign_evidence_matrix`. The two cumulative observations describe one allocation worth 2 core-hours. Match any allocation segments to that job, directory and allocation epoch, excluding step records. A conflicting task in a nested analysis or collection result blocks attribution. Recover the matching receipt. If a submission acknowledgement is contradictory or uncertain, reconcile the task, directory and job before retrying. Scheduler acceptance, successful parsing and scientific qualification are separate observations.

For a periodic saddle whose interpretation depends on verified relaxation towards both endpoints, apply the `strict-neb-directions` fragment below to its existing NEB binding. The bridge checks the two direction records and their distinct OUTCAR digests, along with thermal closure and both nonnegative activation free energies in eV. In an exploratory run the response reports whether downhill evidence was supplied and checked. For strict replay, obtain both producer receipts and replace the failed binding before retry.

Set `tolerance_ev` to a positive finite number justified by the endpoint evidence. The example uses 0.00001 eV for a synthetic replay. A boolean or numeric string blocks the handoff. Inspect `rates[].neb_evidence` for the source direction, endpoint identities, tolerance and `network_reaction_ev`. The solver keeps the producer's barrier in the selected direction and uses the network reaction energy to close the reverse barrier. `reverse_barrier_adjustment_ev` is the signed difference from the corresponding source barrier. Compare that difference with kBT before interpreting rate changes. To reverse the channel swap reactants and products, set `neb.direction="reverse"` and keep the original source endpoints. On a mismatch, review the source minima, thermal corrections and reference states before retrying.

When independent G, H and S are supplied, the transition free energy must match the selected network reactant plus its forward barrier. Check both reconstructed activation energies after reversal. A tolerance on the endpoint comparison does not relax the independent thermal checks.

For a historical input, `periodic_review` checks a supplied observation before kinetic reuse. This synthetic zero-energy example should return `energy_sigma0_ev=0`, `historical_observation_only` and `scientific_qualification_passed=false`. Preserve the source digest, finite numeric energies and positive Kelvin temperature when applicable. On `BLOCK`, restore the source values. Do not substitute a boolean or turn a missing correction into zero. A static observation alone supplies no kinetic barrier.

**同批复核吸附末态（完整、脱附、解离、迁氢或证据不足）。** For each
completed relaxation, pass the unchanged `scientific_assessment` object
from `vasp_acceptance_by_family` as a `periodic_review` handoff. In
`bridge_batch`, request each item in `detail_ids`. Use the actual review
gate, never replace a failed source gate with PASS. Read
`endpoint_identity.classification`, `changes` and `evidence_gaps` beside
`numerical_convergence` and `energy_sigma0_ev`. The assessment's
`source_original_species_metric_eligible` concerns the original geometry
checks only. The observation is not a static reference or a free energy.
Keep the actual endpoint under a distinct identity when changed, verify
unknown contacts, and obtain matched static and thermal data before
building a reaction step. A transferred H does not by itself establish
a proton or electron transfer mechanism.

Use the matching artifact's 64 lowercase hexadecimal SHA-256 characters in the following
example. The zero is a valid electronic energy. Adding `"summary":{"energy_sigma0_ev":-0.02}`
to this handoff should return `BLOCK` because it conflicts with the selected energy.
Recover the original value from the same artifact before rerunning the check.

```json mcp=chem_compute_campaign_plan_followups case=kinetic-parent-energy
{
  "task": {
    "task_id": "synthetic-zero",
    "task_family": "periodic_review",
    "gate_status": "PASS",
    "handoff": {
      "energy_kind": "e_0_energy",
      "energy_unit": "eV",
      "artifact_sha256": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
      "energy_ev": 0
    }
  }
}
```

Each of the three harmonic states needs a lowercase, 64-character hexadecimal OUTCAR digest. Use one-based integer indices for `excluded_imaginary_mode_indices`, an empty list at each minimum and one index at the saddle. When `modes` is present its consecutive indices and boolean imaginary flags must match that list. Check `rates[].neb_evidence.excluded_imaginary_mode_index` and `full_frequency_modes_checked`. The latter indicates a consistency check against all three supplied mode lists. A compact historical receipt omitting a list cannot establish that check. Digest syntax alone cannot verify the original files. For `invalid_neb_frequency_evidence`, re-export the harmonic states from the matching calculations before retrying. Keep the upstream endpoint and downhill checks separate.

Use distinct `qualification_id` values and transition names. The consumer strips leading and trailing whitespace from both before joining the rate to its evidence. Check the emitted `qualification_id`, source direction and frequency digests before downstream replay.

Check blockers on the report, gate, harmonic barriers and endpoint comparison before
`periodic_review` or rate binding. Recover a consistent source receipt if a blocker remains
or the image maximum disagrees with the electronic barriers. Preserve the supplied energy
path and source labels when reversing the network step. Swap the reactant and product,
set `neb.direction="reverse"`, and check that the signed reaction energy changes sign and
the thermal rates exchange directions at the same reference state. This review covers
fixed-reference data. A constant-potential barrier needs separate evidence.

Check both directional thermal records, even if only one direction is requested.
When TST rates are supplied with a full directional profile, both `periodic_review`
and the kinetic consumer recalculate the rates and their logarithms. For auxiliary
temperatures inspect `neb_evidence.thermal_grid.network_tst.rows` individually.
An explicitly failed temperature has `status="unresolved"`, a reason and null rates.
Do not use that row in a fit. A failure at the network temperature prevents rate
binding. After recovery, replay the original reference and each affected temperature.

For a standard NEB with a TOTEN path, pass the complete inner result of
`vasp_neb_band_diagnostics` as `band_diagnostics` beside `neb_qualification` in
`periodic_review`, and beside `report` in the step's `neb` binding. Preserve the
signed report. Check identical image IDs and final internal step, matching
TOTEN, verified optimizer projections and a maximum below the reported
threshold. For example, 0.05 eV/Å against 0.02 eV/Å blocks rate reuse even if
the diagnostic returned `ok`. Recollect unsynchronized or incomplete images
and rerun the band diagnostic. Do not apply this standard projection check to
CI, DNEB or variable-cell paths. A raw Cartesian maximum, tangent component
and projected optimizer maximum measure different quantities.

Inspect `path_review` on the observation and `rates[].neb_evidence.path_review`.
Historical receipts without a band diagnostic retain their original review
scope with `optimizer_projection_checked=false`. A numerical match alone
does not verify the source geometry, constraints or method. Keep the
original artifacts for those checks.

For a discrete NEB maximum, check both electronic barriers before applying thermal corrections. Supply a nonblank method version and distinct endpoint identities. If any mode in a state's spectrum supplies a numerical frequency or energy, include both columns for all modes of that state. Exact zero frequency needs a separate treatment. The bridge recomputes the zero-point energy from the real modes, excluding the imaginary saddle mode. Check `rates[].neb_evidence.zero_point_from_modes_checked` for all three states. Historical mode indices alone can establish the excluded index but cannot verify the numerical zero-point correction.

**Fragment:** Use on an existing periodic NEB step with independent downhill receipts.

```json mcp=chem_compute_campaign_plan_followups case=strict-neb-directions
{
  "task": {
    "handoff": {
      "steps": [
        {"ts": "diffusion", "neb": {"require_verified_downhill": true, "tolerance_ev": 0.00001}}
      ]
    }
  }
}
```

### 用已存反应自由能和过渡态势垒准备动力学模型 · 判断各步对产物速率的影响

Inspect a saved `periodic_review` NEB task with `kinetic_channel:{}` for the
thermal barriers **in the source direction** and missing mapping fields.
Compare `observation.electronic_path` (source images, peak coordinate in Å,
electronic barriers in eV) with the harmonic barriers in `observation`.
`checked` means the discrete maximum and both barriers matched the image
energies, not that projected forces or downhill relaxations were verified.
When only the electronic path is available, keep it for path review.
For rates, obtain `vasp_neb_qualify_barrier` with `harmonic_correction`
for both minima and the saddle plus `endpoint_comparison`; never assume
zero corrections. Supply the complete inner result as `neb_qualification`.
For the signed baseline names, set only `reference_from_task_id` inside
`kinetic_channel`. Read `reference_options.states` (up to 12), then
`state_offset:next_offset` when more remain. The preview describes the
stored rows, not verified connectivity. Use the adsorption free-energy
receipt in the same snapshot. Identify the source endpoints yourself: equal energy or
a similar name is not evidence of connectivity. Direction reverses the
network channel, not the source labels. Check `reference.reactant` and
`reference.product` for the mapped single hop: the forward activation free
energy is relative to that reactant. Use a justified tolerance in eV.

**Recorded:** 同一快照的 NEB 与双端点自由能表。替换批次、令牌、任务、方向、基准态和容差；只读生成通道片段，不会求解。将 item_patch 合入完整的开放网络后，通过 handoff.steady_review 指定产物、不同初态和扰动步长，读 degree_of_rate_control。只有数值时直接准备开放网络，勿虚构快照；见 KIN11。

```json mcp=chem_compute_campaign_plan_followups case=recorded-neb-channel
{"task":{"task_family":"bridge_batch","project_id":"fixture","source_ref":"synthetic",
 "batch_ref":"hopping","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"saddle","kinetic_channel":{
   "reference_from_task_id":"minima","initial":"H*","final":"H_bridge*",
   "ts":"hop","reference_state":"CHE","direction":"forward","tolerance_ev":0.00001
 }}}}}
```

Review `kinetic_channel.reference` against the signed baseline, **not** a
voltage-shifted plot. A returned `item_patch` is one incomplete network
item. Merge the two links and `periodic_state` into your existing network;
append or replace the corresponding step, not the entire step list. Do not
copy barrier values or the source tables. Retain the source snapshot and
use `changes` only after completing `required` and reviewing the Eyring
assumptions. For a compact historic spectrum independently confirm the
imaginary mode count. Never infer initial coverages, site capacities,
the other steps, or experimental prefactors from this fragment.

**从通道到速率控制度。** 保留 `item_patch` 的父任务绑定，把片段的 `periodic_state` 和相应 `steps` 合入完整的 `model="open"` 网络。补齐进出料、活度、位点池、初态和积分时间；不要重复填写已绑定的自由能和势垒。在 `handoff.steady_review` 中指定目标储库 `product`、不同起点 `initials`、`coverage_tolerance` 和对称扰动 `step_ev`。沿用批次与令牌，用新任务 ID 和实际门控提交 `changes`，在 `detail_ids` 指定该 ID。已有完整扫描时先检查已存结果，缺控制度再查 `stored-local-control`。

读 `details[任务ID].required_followups[0].steady_review`。核对多初态及扰动前后的稳态与正净通量，再按过渡态比较 `degree_of_rate_control`，将步长减半复核。若有 `control_unavailable`，保留原因，不把未分辨结果当成零。最高正向势垒不一定最影响速率；控制度也不证明唯一机理。见[判断与复算 KIN11](decisions.md)和[完整合成网络](product-control.md)。

For a **neutral**, fixed-pressure ideal-gas model with explicit site
density, standard pressures and an isothermal reservoir scan, a
`cantera_from_task` child may select one recorded `condition_index` on
the linked grid. Keep both periodic parent links. No table, barrier or
network copy is needed on the Cantera item. Verify the reconstructed
pressure (activity times that species' original standard pressure),
`periodic_system_ref`, `periodic_species`, and the grid digest under
`parent_comparison`. This is an engine comparison, not support for
mapping a charged CHE network to a neutral gas mechanism.

To share a three-minimum receipt, add e.g.
`"additional_channels":[{"task_id":"another","initial":"H_bridge*","final":"H_hollow*","ts":"other","direction":"reverse","tolerance_ev":0.00001}]`
inside `kinetic_channel`. This names another existing NEB parent. Both
hops share the explicit reference state; all declared endpoints together
must match the signed table. Review `reference.channels` by TS name.
The fragment contains each selected species once, even at a shared endpoint.
Do not extend the mapping merely to consume unrelated rows.

### Compare recorded surface paths · 复用已存吸附态与过渡态比较候选反应路径

**Recorded:** 同一批次、同一签名自由能基准。替换快照、态名、路径、方向和容差；先独立核实每条 NEB 的端点结构，再按行进顺序给出态名。不同起点需指定共同零点。

```json mcp=chem_compute_campaign_plan_followups case=recorded-surface-paths
{"task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"routes",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"first","kinetic_channel":{
   "reference_from_task_id":"minima","reference_state":"CHE","zero_state":"H*",
   "initial":"H*","final":"H_bridge*","ts":"hop","direction":"forward","tolerance_ev":0.00001,
   "additional_channels":[
     {"task_id":"second","initial":"H_bridge*","final":"H_hollow*","ts":"next","direction":"reverse","tolerance_ev":0.00001},
     {"task_id":"direct","initial":"H*","final":"H_hollow*","ts":"skip","direction":"forward","tolerance_ev":0.00001}],
   "pathways":[
     {"path_id":"via","states":["H*","H_bridge*","H_hollow*"],"transition_states":["hop","next"]},
     {"path_id":"direct","states":["H*","H_hollow*"],"transition_states":["skip"]},
     {"path_id":"back","states":["H_hollow*","H_bridge*","H*"],"transition_states":["next","hop"]}]
 }}}}}
```

Each leg takes a TS name or `null` (unknown, never zero). Compare only
equal-composition hops with matching references. Minimum levels use signed
G, not voltage-shifted CHE display values. TS levels add the outgoing
barrier to the starting level of each leg. Check source barriers and the
binding-direction reverse adjustment before interpreting the path. These
are not constant-potential barriers, kinetic rankings or verified geometries.

If no NEBs are available, inspect `task_id:"minima"` directly, passing only
`pathways` and optionally `zero_state` in `kinetic_channel`. Use e.g.
`"transition_states":[null,null]` for three minima. The source table retains
unknown legs with blank barriers, endpoint differences and missing-state reasons.

If a reference is withdrawn, refresh the named CHE pathways with
`chem_compute_project_free_energy`. Replace the `minima` parent in
`bridge_batch.changes` with that **whole** receipt, including
`unavailable_states` and `reference_impacts`. Use the **returned**
`snapshot_token` for inspection and exports. Older tokens are historical
snapshots, not a check of current references. Affected paths have no
levels or kinetic fragment; independent paths can still use the retained
rows. If the common zero was lost, explicitly select a valid new zero.

Reuse the same `task` in `visualization_scientific_plot` with `operation:"save"`,
`project_root` and `path:"paths.plot.json"` (no document). Repeat with
`format:"csv",path:"paths.csv"` for the per-path source table. Match
`figure_identity`; use `load` or `export` on the JSON. Separated plateaus are
indexed by position in each path, not aligned chemical identities. For each
minimum, sum `coefficient × energy_ev` in `static_components` to audit the
electronic term. Check frame IDs as well as hashes: equal support energies
need not come from the same recorded frame.

**From selected paths to rate and coverage models · 同一批次比较两条路径的瞬态覆盖度**

A fully mapped path has a `kinetic_fragment`, not a solved network. Use
its `item_patch` in a new batch change with a **fresh** task ID, not the
path name if that would overwrite a source. Supply your gate status and
review `required`. Preserve `depends_on`, `reference_from_task_id`,
`neb_from_task_ids`, the supplied channel steps and `periodic_state`.
`selected_species` explicitly selects the listed minima from the parent;
the older `species` binding still requires the whole table. Do not add
another copy of an omitted minimum by hand.

For the synthetic example, use the `signed-surface-pair` template's pools,
species, CHE conditions, 1 s horizon, tolerance and **first** adsorption
step only. Append the selected fragment's reversible steps. Set initial
`*` to 1 and each selected adsorbate to 0. Submit the two changes together
against the same `since_token` with both new IDs in `detail_ids`.
At 300 K the synthetic direct (.63/.55 eV) and via (two .83/.79 eV)
models give H_hollow* coverages of 0.017992 and 0.000787 respectively.
These are separate transient model predictions with an assumed adsorption
step and Eyring prefactor, not measured selectivities. A reverse traversal
reuses the same reversible channels; it is not an extra parallel reaction.

**Closed alternative · 纯迁移、无储库交换的单占位瞬态。** For a fixed
population interconverting among single-site states, take the same linked
`item_patch` **before** adding an adsorption step. If `closed_alternative`
is shown, explicitly set `handoff.model` to `"closed"`. For the synthetic
direct route, set `handoff.initial` to `{"H*":1,"H_hollow*":0}` and
`handoff.time_s` to `0.002`. Include `"H_bridge*":0` for the via route.
Use separate new task IDs and your reviewed gate. No vacancy, external
species, potential shifts, pools, or exchange steps. The initial fractions
sum to one; each reversible hop must retain its NEB link and imaginary-mode
evidence. A missing barrier leaves a static profile only. The result is
population redistribution at the signed reference with Eyring transmission
one, not a lattice diffusion coefficient, steady-state turnover or yield.

To see intermediate populations rather than repeating a full solve, supply
`handoff.sample_times_s`, e.g. `[0,0.0001,0.001,0.002]` for the example
above. This also works with the original closed isomerization receipt.
Supply strictly increasing seconds within `[0,time_s]`. Only those times
appear in `history`, with coverage, residual and net flux by reversible TS.
The final result remains at `time_s` even if it is not requested in history.

### Reopen two model endpoints · 对比已保存的动力学单点速率与覆盖度

**Recorded:** 替换快照、两条已求解任务、态名和通道名。读取同一签名表关联的两条开放或两条封闭网络，不重复求解。

```json mcp=chem_compute_campaign_plan_followups case=recorded-path-predictions
{"task":{"task_family":"bridge_batch","project_id":"test","batch_ref":"routes",
 "source_ref":"synthetic","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"predict-via","kinetic_channel":{"prediction":{
   "compare_task_id":"predict-direct","surface":["H_hollow*","H_bridge*"],"channels":["hop","skip"]
 }}}}}}
```

Use the **post-solve** token. For two linked routes of the same model type, set
`prediction.time_s` to a common recorded time (e.g. `0.0001`) for a
sample-to-sample comparison. No interpolation or nearest-neighbor matching.
Omit it to inspect the two endpoints. Review `kinetic_channel.conditions`, the candidate
overrides and `mismatches`. Only matched amounts receive a candidate-minus-baseline
difference. An absent species or step is null, not zero. For two closed single-site tasks,
`surface_basis` denotes fractions of the conserved population; no gas activity
is implied. Open-network amounts per reference site are not occupied site
fractions for multidentate species. Do not mix these bases.
Check reactants and products for each rate; step names alone do not establish
direction or identity. Keep rate constants separate from directional and net
fluxes. If present, instantaneous constants include the terminal coverage effect.
An endpoint residual is not a steady window or evidence for a mechanism.

For open models, request e.g. `"reservoirs":["H+","e"]` inside `prediction`.
The result separates net production per reference site per second from the
signed amount accumulated per site since the initial time. Positive denotes
release; negative denotes consumption, not a negative selectivity. These
are not gross formation rates or Faradaic efficiencies. At an intermediate
open sample, terminal channel fluxes and rate constants are withheld: the
history records net exchange but not each elementary rate at that instant.

### Isothermal NEB sweep · 复用正逆势垒比较不同活度

Start with the complete, reviewed open-network item from
[`neb-channel-parent`](../../chem-real-compute-orchestration/references/workflows.md).
Keep the NEB parent unchanged. With a saved batch reuse its exact identifiers
and `since_token`; submit the modified network item in `changes` rather than
resending the parent. In the child keep `depends_on`, `neb_from_task_ids`,
both surface endpoints and direction, matching temperature, method,
reference state and justified `tolerance_ev`. The resolved network schema
applies **after** the parent supplies the NEB report: do not also enter the
barrier or add a second thermal correction. Verify initial populations, site
capacities, standard states, activities and the other reaction steps separately.

**Fragment:** 等温活度扫描：合入原有动力学网络；将合成 H 活度替换为相同标准态的实际无量纲活度。

```json mcp=chem_compute_campaign_plan_followups case=neb-activity-sweep
{"task":{"handoff":{"condition_sweep":{"reservoir_cases":[
  {"id":"lean","activities":{"H":0.5},"evidence":"synthetic dilute H"},
  {"id":"rich","activities":{"H":2.0},"evidence":"synthetic concentrated H"}
]}}}}
```

Check `neb_reference.channels` and each row's `reservoir`. The model uses
Eyring rates (kBT/h, unit transmission) at the reviewed temperature, not
fitted prefactors. This is not constant-potential barrier evidence. Changing
reservoir activity affects mass action, not the stored standard barriers.
Do not reuse one temperature across a scan or apply a second potential-response
grid. Inspect `page:{"limit":1,"detail":"full","offset":0}` for
`prediction.rates[].neb_evidence`, including source direction, frequency hashes
and the adjustment of the reverse barrier for the network endpoints.

### Temperature-dependent NEB barriers · 多温振动势垒与温度扫描

只有电子势垒时，不能把它当作实测温度下的活化自由能。按同一能量约定补初态、鞍点和终态的频率，逐温度核对 ΔG‡(T) = ΔE‡ + ΔU振动(T) − TΔS振动(T)，逆向改用终态作基准。仅有一个温度的修正不代表其余温度。查各温度的 `conditions[].reason`：缺项会标明方向或状态、温度和字段；修正被标为电子能或来源未核实时，不为该点生成已核实的谐振速率。

若只想探索固定势垒假设，独立提交用户参数网络，不挂接未完成的 NEB 回执。逐温度显式填写假设的 `species_g_ev` 和 `forward_barriers_ev`，用 `evidence` 说明以电子能近似自由能、忽略的修正及适用范围。这里的 Eyring 前因子仍随温度改变。自由文本仅记录声明，不能证明热修正、反应方向或实验有效性。

When every linked NEB report has a reviewed harmonic temperature grid,
keep the same hop mappings. In each `condition_sweep.temperatures` row,
give `temperature_k`, `evidence`, all `species_g_ev` on the same basis, and
`forward_barriers_ev` for **only** the other steps ({} if none). A single
signed state table is not a multi-temperature species reference.
Read `conditions[].neb_barriers_ev` in network direction, not the baseline
`neb_reference`. Full detail retains source-direction terms and the exact
grid index. This uses fixed geometries, not temperature-relaxed structures.

To reopen a saved scan's original hop, use `kinetic_sweep.neb_trace` (also
in the first dataset's `source.analysis_input_identity`). Within the same
batch scope, pass its `since_token` and `channels[ts].snapshot_page` to
inspect `input.handoff.neb_qualification` or the inline
`input.handoff.steps[step_index].neb.report`. CSV has `snapshot_token` and
`neb_sources`. Use the point's zero-based `thermal_grid_index` in the source
`harmonic_barriers.temperature_rows`, **not** the scan index. For a reverse
binding read the source reverse term for network forward. This is the
unperturbed hop even when inspecting a local control derivative.

Explicit directional temperatures must agree with the row. Keep the original
eV barrier; any accompanying `harmonic_free_energy_barrier_kj_mol` must convert
to that same value. Never relabel the eV field as a molar quantity. A conflict
in an auxiliary row withholds that temperature, not the other checked points.
Missing, unresolved or thermodynamically inconsistent points fail locally;
no interpolation, copied enthalpy or double counting of zero-point energy.

### Local apparent reaction order · 已保存的活度扫描求局部表观反应级数

Select three recorded indices in increasing dimensionless
activity order; they need not be adjacent or equally spaced. Replace the
task ID, species, indices and add other saved `page_ids` when needed.

**Fragment:** Merge into the original batch scope and supply its snapshot token.

```json mcp=chem_compute_campaign_plan_followups case=local-activity-order
{"task":{"snapshot_page":{"inspect":{"task_id":"scan","kinetic_sweep":{
  "axis":"activity","activity_species":"A","species":"B",
  "metric":"reservoir_production_per_site_s","local_order_indices":[0,1,2]}}}}}
```

Read `local_order.points`, `left_slope`, `right_slope` and `value`.
The latter estimates d ln(net B production) / d ln(a_A) at the middle
sample by differentiating the quadratic through three log-log points.
The opposite log spacing weights each side slope. Compare both sides
and repeat at narrower spacing before interpreting; this is neither
an elementary order nor a pressure or full-range law. No new solve.
Require unchanged temperature, potential, pH and other activities;
positive net production above recorded resolution; and a supported
terminal sample window (not proof of unique steady state). Missing or
incompatible points return a reason, not a fitted zero. Keep the
three indices with the result when exporting the sweep CSV.

### Apparent activation energy · 已保存的温度扫描求局部表观活化能

Select three existing indices in increasing K. Each must have its own
temperature evidence, a resolved positive net product rate and a
supported terminal sample window. Hold reservoir activities, pH and
electrode potential on **one chosen scale** fixed. Changing scales can
change which thermal triplets qualify. Do not apply another CHE correction.

**Fragment:** Merge into the original batch scope and supply its snapshot token.

```json mcp=chem_compute_campaign_plan_followups case=local-activation-energy
{"task":{"snapshot_page":{"inspect":{"task_id":"scan","kinetic_sweep":{
  "axis":"temperature_k","species":"B","metric":"reservoir_production_per_site_s",
  "local_activation_indices":[0,2,4]}}}}}
```

`local_activation_ev.value` estimates −kB d ln(net production) / d(1/T)
in eV at the middle temperature. `left_ev` and `right_ev` are signed
two-point estimates. The central result weights them by the opposite
reciprocal-temperature spacing. Compare both sides and the inputs in
`points`; curvature or noise may make this window unrepresentative.
Only the middle row carries the value in a sweep CSV. A change in
coverage or prefactor can affect this slope: it is **not** an elementary
barrier, a mechanism assignment or a global Arrhenius fit.

### Coverage versus reservoir activity · 表面覆盖度随活度变化

**Recorded:** 用已存的等温扫描作图，替换批次、令牌、任务和物种名。活度无量纲，不是压力。

```json mcp=chem_compute_campaign_plan_followups case=recorded-activity
{"task":{"task_family":"bridge_batch","project_id":"fixture","source_ref":"synthetic",
 "batch_ref":"hopping","changes_only":true,"since_token":"REPLACE_WITH_SNAPSHOT_TOKEN",
 "snapshot_page":{"inspect":{"task_id":"grid","kinetic_sweep":{
   "axis":"activity","activity_species":"H","metric":"coverage","species":"H_bridge",
   "include_plot":true,"include_table":true
 }}}}}
```

Read `kinetic_sweep_options.axes.activity.controls` on a recorded page
for available activity names and ranges. `activity_species` is the
controlled reservoir; `species` is the response. Only explicit overrides
in `reservoir_cases[].activities` supply x coordinates. A stored zero is
valid; an omitted override is not zero. Each combination of other explicit
activities, temperature, pH and applied potential forms a separate series.
The same axis works in `page.plot` and the usual saved CSV route.

### Other backend interfaces

The names below refer to other software versions and workbench operations. Use live MCP discovery for callable names.

按需查[实测案例](knowledge-protocol.md)或[历史审阅笔记](cases.md)。在[项目知识库](../../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-reaction-kinetics`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

Use shared business services and discover current kinetics operations. A model plan or library import is not execution. Use mature numerical solvers with bound network/parameter provenance; do not reimplement an existing solver as a prompt script or wrap a site-custom group script as the product capability.

The implemented mean-field route is described in `repo:docs/microkinetics.md`. Query `microkinetics_schema` through the shared analysis service, execute `microkinetics_run`, and export with `microkinetics_export`. The native research menu provides species, independent site-pool and elementary-step tables, conditions and a reaction graph over this service. The native parameter-scan tab calls `microkinetics_scan` and compares coverage, product flux, selectivity and steady-state residuals at each integration endpoint. Complete scan results can be saved as JSON. `microkinetics_rate_control` is available through the shared analysis service.

For gas-phase unimolecular networks, query `microkinetics_molecular_schema` and call `microkinetics_molecular_run` with complete parameters of independently verified molecular workflows. Bind one unique saddle to each declared pathway, check thermal consistency, the real-mode ZPE, endpoint identity, direction, transmission coefficient and units. Verify the time profile against the [two-state solution and torsion case](molecular-tst.md). Treat signed displacement agreement as a check on starting coordinates only. See `repo:docs/microkinetics.md`.

Before importing a Gaussian or ORCA result into a network, verify both IRC directions against separately optimized minima, with a consistent atom map and the declared reactant/product assignment. For a complete unimolecular result pass the returned `reaction_free_energies` document as `task.handoff.molecular` in `chem_compute_campaign_plan_followups` with the initial populations in `task.handoff.initial` and duration in `task.handoff.time_s`. For a Gaussian radical check both spin values against S(S+1). Review unresolved thermal or spin flags before using the affected term.

**Reopening a molecular rate or barrier plot.** Historical values are not
evidence that today's files match. For a native rate receipt inspect
`source_review.current_files=not_checked`. Only after confirming the project
and authorized paths, pass `source_review.sources` as `parameters.sources`
to `visualization_molecular_analysis`, operation `output_summaries`, detail
`compact`. For a saved molecular level plot use `visualization_scientific_plot`
load, then each dataset's `source.output_identity` path and SHA-256 as
`path` and `expected_sha256` with the recorded engine and level (including
the refined single-point level). Check every row. A revision mismatch or
missing source leaves the old result readable but not current. Recheck
the affected stationary geometry, IRC and any companion trajectory or
mode files using the original reaction request before reusing the result.
Log pins alone do not validate the chemistry or cover all ancillary files.
An older rate-only receipt with just `analysis_id` cannot identify these
files: request the original molecular report or matching plot, never guess
filenames.


Use the following small open-shell case to check reference states with real Opt/Freq logs. The printed pressure is 1 atm even for PCM water. At 298.15 K, switching only `target` from `1atm` to `1M` adds RT ln(RT × 1000 mol m⁻³ / 101325 Pa) per species and subtracts 7.926 kJ/mol from ΔG for 2 OH → H₂O₂. Solvent effects require separate electronic-structure calculations at the same level. This minimal basis calculation checks units and identities. Without a saddle it supplies thermodynamics only. [Gaussian partition functions](https://gaussian.com/wp-content/uploads/dl/thermo.pdf)

```json mcp=visualization_molecular_analysis case=radical_reference
{"server":"visualization","tool":"visualization_molecular_analysis","arguments":{"project_root":"/path/to/project","operation":"reaction_free_energies","engine":"gaussian","parameters":{"method":"UHF","basis":"STO-3G","environment":"Water","temperature_k":298.15,"reference":"1atm","target":"1M","species":{"oh":{"atomnos":[8,1],"charge":0,"multiplicity":2,"role":"minimum","conformers":[{"path":"oh.log","degeneracy":1}]},"peroxide":{"atomnos":[8,8,1,1],"charge":0,"multiplicity":1,"role":"minimum","conformers":[{"path":"peroxide.log","degeneracy":1}]}},"reactions":[{"label":"OH recombination","reactants":{"oh":2},"products":{"peroxide":1}}],"spin_tolerance":0.01,"solvation_model":"PCM"}}}
```

MKM needs explicit species, site occupancy and conservation, elementary forward/reverse steps, rate convention/units, activities, temperature, initial coverage and integration/steady-state tolerances. Include vacancy balance and verify coverage positivity and total sites. Preserve rate constants or transition-state free energies and standard states. For potential dependence state potential reference, sign, electron stoichiometry, transfer coefficient and temperature; do not assume a universal Butler–Volmer direction.

Use `site_capacities` and each species' `site_occupancies` for independent pools and competing occupancy. Fractions are counts per reference site, not necessarily bounded by one; activities divide these by `activity_standard`. Supply complete `species_composition` and/or `species_charges` to check elements/charge. Missing metadata remains unknown. Positive `reduction_electrons` denotes implicit incoming electrons; do not count the same electrons again as explicit reactants. Input chemical identities remain user declarations.

TST steps require supplied standard-state `forward_barrier_ev` and `reaction_free_energy_ev`; forward/reverse share one transition state and use kBT/h. This converts supplied free energies, not raw DFT energies or automatic entropy corrections. Declared ΔG must agree with explicit positive rate ratios; complete ΔG networks also reject inconsistent closed stoichiometric cycles. Barrier/standard-state adequacy still needs independent evidence.

Report time evolution, forward/reverse/net rates, coverage, steady-state residual and TOF normalization. Selectivity requires explicit product definitions and comparable fluxes. Rate-control sensitivity requires paired perturbations of the same transition state with thermodynamic consistency; changing a single rate independently is not automatically a Campbell degree of rate control.

`refine_steady_state` returns a separate constrained local steady root without replacing transient samples. It computes the dynamic stoichiometric matrix's left null space and anchors all linear invariants to the declared initial state, including disconnected reaction families and inert species. Inspect the reported invariant residual, rank cutoff and steady derivative; compatibility does not prove uniqueness or kinetic reachability. Scans independently restart the declared initial state. For SHE/RHE and pH coupling, pass the explicit `electrochemical` convention and reference pH documented in `repo:docs/microkinetics.md`. The solver normalizes both voltage endpoints to SHE and applies 10^-pH to the declared proton reservoir. Use reference-potential rate coefficients at unit activities and verify the origins of any pre-corrected free energies to avoid counting the pH term twice. Temperature scans require TST steps. Paired-TS DRC requires positive selected-product flux and steady residuals at baseline and both perturbations. Check perturbation-size convergence and alternate initial states before interpretation.

Spatial kMC needs lattice/site identities and adjacency, state-dependent event eligibility, diffusion/adsorption/desorption/reaction events, rate units and physical time mapping. Generic well-mixed SSA is not a surface lattice model. Record RNG seed, replicas, equilibration, observation length, finite-size effects and uncertainties. Preserve failed/absorbing states. MD/DFT/MLP-derived barriers need source and method identity; a formal multiscale link does not validate the rates.

The spatial MCP route accepts explicit site graphs or generated periodic repeats, one- to three-site event rules, signed reservoir changes and sourced rates per matching assignment. Verify [surface atoms, periodic images and coordination](slab-periodic-neighbors.md) when constructing a graph from a slab. Bind the site mapping and rate evidence to the actual source structure. Check the declared composition, rate conventions and reservoir activities before interpreting the model.

For kinetic inference, condition ranges for potential and pH must have finite ordered endpoints containing the selected value. Temperature, pH, reference pH, potential and reference potential are finite scalar values. Potential-response grids require strictly increasing finite potentials, an in-grid target, and an explicit reference point. These checks reject unit or range mistakes before forward integration. The inference model records eV energy shifts, K temperature, V potential and declared observable units. A concentration is converted to a dimensionless activity only through the declared standard state and activity model.

SciPy least_squares is the native inverse solver. Its result is a bounded local fit with sampled forward integration and checkpointed budgets. Instantaneous coverage observations can share a dense BDF trajectory with a later observation. Flux, window endpoints and steady-window checks retain endpoint integrations. CatMAP, Cantera and SUNDIALS can serve as separately versioned forward or cross-check implementations with recorded state ordering, rate convention, standard state, activity convention and tolerance. Compare results condition by condition before using an external result as an equivalent solution. [SciPy solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)

Discover the available routes with the following call. Cantera reports `runtime_status="available"` after an import and interface check. Read `native_operations` separately for the bundled and mapped routes. The check runs without integrating a model. A missing module, failed import or missing interface is reported as `unavailable`. Use `recovery.retry_discovery` after switching to a compatible MCP runtime. The matched closed-network replay remains available with a versioned coverage observation and its source SHA-256. CatMAP reports `external_replay_only` even when its module is visible. Follow `recovery.sequence` to export, run a reviewed model in its own environment, and return the coverage data. [Cantera kinetics API](https://www.cantera.org/3.1/python/kinetics.html)

```json mcp=chem_compute_campaign_plan_followups case=kinetics-backend-probe
{"task": {"task_family": "microkinetics", "schema": "backend_probe"}}
```

Read `condition_limits` before selecting either external backend. Cantera's native non-equilibrium evidence is limited to fixed gas reservoirs and mechanism-defined coverage interactions. Its native surface route does not apply CHE, pH, potential protocols or dynamic film inventories, while mapped barrier sensitivity is a paired local diagnostic. CatMAP remains data-only at this boundary. It can classify a caller-supplied signed gas flux as driven and derive selectivity from those fluxes, but it cannot execute electrochemical conditions, dynamic inventories or rate-control perturbations. Use the internal open MKM route for CHE, pH, potential steps, finite films and explicit lateral interactions, then preserve its standard state and per-reference-site units in any downstream handoff.

Check `condition_limits` before selecting a backend. Preserve the original potential reference, pH, reservoir standard state and film inventory for electrochemical or transport-controlled conditions. Use the internal `model="open"` input with its CHE or potential table and film boundary for those conditions. A gas pressure in Pa or bar describes a gas reservoir. Use declared activities in the internal model for liquid or non-ideal reservoirs.

Discover `schema=external_kinetics_replay` and apply this fragment to the matching closed single-pool network and its free-energy receipt. Coverage fractions are dimensionless. List species in the order of the external values. CatMAP requires a unique descriptor match. Cantera requires the same initial coverages and elapsed seconds as the network. Inspect the residual in s⁻¹ for both and the maximum absolute transient coverage difference for Cantera. The source version and digest are supplied by the caller. Correct the context or run the matching case again on rejection.

<a id="cantera-gas"></a>

### 均相气体混合：不同温度下哪些反应生成或消耗甲基自由基？

通过 `chem_compute_campaign_plan_followups` 的 microkinetics 任务查 `handoff={"cantera_schema":"gas"}`，无需假造表面覆盖度。先确认机理（内置 gri30.yaml 或 h2o2.yaml）、总压 Pa、温度 K、归一化摩尔分数和目标物种。只有温度和进料时请补问，不默认常压。甲烷与氧气要选含碳机理，不能用 h2o2.yaml。先经 `schema=backend_probe` 查看可用机理，按实际门控查格式，不执行求解。

**Fixture:** 公开 GRI-Mech 3.0 与合成进料。稀释气、配比、压强、两个温度值及 PASS 仅供演示，不是用户条件或授权。

```json mcp=chem_compute_campaign_plan_followups case=cantera-gas
{"task":{"task_id":"gas-feed","task_family":"microkinetics","gate_status":"PASS",
  "handoff":{"cantera_gas":{"mechanism":"gri30.yaml","gas_mole_fractions":{"CH4":0.1,"O2":0.2,"N2":0.7},"temperatures_k":[1500,2000],"pressure_pa":101325,"target_species":"CH3"}}}}
```

这是各独立初态的瞬时体积源项（kmol m⁻³ s⁻¹）。检查 `within_thermo_range`。按反应式书写方向，净贡献 = 目标净计量数 ×（正向进度速率 − 逆向进度速率）；负数为净消耗。相同计量的旁观部分抵消。各温度的 `contributions` 保留净贡献绝对值前十及所有温度的主要生成和消耗步。用零基 `reaction_index` 跨温度对照，不按行号匹配。`leaders.production/consumption` 指单向生成/消耗最大项，`net_source/net_sink` 指正逆抵消后的最大净源/汇；空值表示无该方向的贡献或净值未超过 `roundoff_allowance`。净值明确跨零表示该步贡献反向，未列出不等于零。总值含未展示反应，用 `native_net` 核对。不能据此推断出口收率、稳态或控速步骤。

已有上述气相回执时，无需重算。向同一工具传 `handoff={"cantera_rate_plot":{"prediction":{"archive":{"path":"gas.json"}}}}`；首次读取后用 `prediction_archive` 固定来源。查 `reversals`：按温度从低到高，仅比较相邻两点均收录且方向可分辨的同编号反应（相同反应式可能有不同编号）。空列表不排除未收录通道反转。总值变号也不意味着某一条反应变号。

将 `document` 交给 `visualization_scientific_plot` 先 save 再 export（format=csv）。`total` 是所有反应合计，不与分项相加；`R数字` 为零基编号。`production` 与 `consumption` 均为非负大小，`net` 保留符号。`not_retained` 的速率留空。气相体积源项不能和按表面积计的通量混合。

**升温后净生成速率的变化由哪些步贡献？** 对初态速率而非累计量，读 `cantera_rate_plot` 的 `net_changes`（相邻温度，高减低，kmol m⁻³ s⁻¹）。`paired_steps` 仅含两边均有数值的同编号反应，按 `delta_net` 绝对值排序；正值也可能是消耗减弱。用同一预测 CSV 的 `total` 两行之差减去这些差值之和，复核 `unattributed_net_change`。单边缺项不补零，余项可能为负，甚至因抵消为零；`closure=incomplete` 不声称完整归因。这里只分解瞬时净速率变化，不判控速或稳态。

追溯反转：从归档生成的新图在 `datasets[].source.analysis_input_identity.gas_feed.prediction_archive` 保留文件与项目摘要，CSV 同名列为 JSON。用 `condition_index` 和 `contribution_index` 从零定位原预测的 `conditions[i].contributions[j]`，再核对温度、反应编号及正逆速率；空的分项索引表示总计或未收录。它们不是图点顺序或机理编号。

图和 CSV 仅是历史快照。确认项目与文件访问授权后，把该 `prediction_archive` 原样填回 `cantera_rate_plot.prediction.archive`，对照返回的 `archive_evidence.prediction_sha256`。缺失或摘要不符不能声称已复核，不去掉摘要重试。没有文件绑定的旧图或直接传入的预测只能凭 `prediction_sha256` 和另行确认的原档对照，不能反推文件仍存在。

**给合作者分享气相对照图**：先确认要分享的数据范围，保留原件，另用不含项目名的文件名和 `output_stem`。

- 只看图：`visualization_scientific_plot` 加载旧图，核对标题、图例、标注和输出元数据后仅交付 SVG/PNG，不附工具回执。默认气相图不展示归档路径；自定义文字仍可能含标识。
- 需按原件复核：经同意再交付绑定版可编辑图或 CSV。二者的 `prediction_archive` 都包含**项目相对路径、文件摘要和项目根摘要**，路径本身可能含项目或样品名。
- 需表和可编辑图但不分享路径：经授权核对原件后，把原气相预测对象（求解回执的 `required_followups[0]`，不是图稿或整个回执）直接传给 `cantera_rate_plot.prediction`，不用 `archive`，另存新图再导出 CSV。核对 `prediction_sha256` 与原图一致。此副本不携带归档绑定，但仍含机理、进料、反应式、数值和可关联的摘要，不是匿名数据。若只剩绑定图，不要直接删字段破坏核验；可先分享经检查的图片，另索原预测。

旧图图例超出画布时，从原气相回执再调用 `cantera_rate_plot`，另存新文件，无需求解。新图用大空心菱形标出总值。相近分项可能在同一坐标上重叠，不能凭点数判断缺测或零值，查 CSV 的 `direction` 和 `net`。只有旧图档时可编辑图例字号后另存，勿覆盖原图。

For a native Cantera surface calculation, discover the domain schema with a gated microkinetics handoff of `{"cantera_schema":"surface"}`, then pass `cantera_surface` as below. The built-in mechanism and phase names are allowlisted. The fixed gas state uses K, Pa and mole fractions summing to one. Interface production rates for both phases are in kmol m⁻² s⁻¹, and the coverage derivative is in s⁻¹. Read the requested transient times in `history`. With `steady_state=true`, the endpoint rates and coverage refer to the subsequent steady solve. The selectivity uses molar net gas production through the interface, for the named products only. A missing Cantera installation or an unknown bare mechanism name blocks the request. Correct the input or retry in a runtime with Cantera available. [Cantera 3.1 kinetics API](https://cantera.org/3.1/python/kinetics.html)

### 项目已有 Cantera 表面反应机理 YAML · 比较不同温度下 CO 和 CO2 的净生成速率

1. 用上面的 `kinetics-backend-probe` 确认 `cantera_surface` 可用。通过 `chem_compute_campaign_plan_followups` 查输入：`{"task":{"task_id":"check","task_family":"microkinetics","gate_status":"PASS","handoff":{"cantera_schema":"surface"}}}`。使用当前绑定的授权项目，证据目录应在项目外。
2. 对明确指定的项目内普通文件调用 `chem_compute_campaign_hash_manifest`：`source_root` 填已核实的项目根目录，`paths` 只列该文件的项目相对路径。核对 `files[0].status` 为 `ok`、`relative_path` 与目标一致、版本正确后，将相对路径和原文件摘要填入下例。不要以裸文件名代替对象，不要自动接受变更后的摘要。
3. 按[实际机理](https://cantera.org/3.2/yaml/phases.html)核对相名、物种、位点密度和初始覆盖度；按问题设定分压对应的总压与摩尔分数、温度和观测时间。读 `required_followups[0].temperature_comparison.conditions` 的 `gas_species_net_production`（kmol m⁻² s⁻¹）、`gas_flux_status` 与 `steady`。这是相同进料下各自独立的等温点，不是升温轨迹。

**Fixture:** 项目自有表面反应机理文件比较不同温度下产物速率。此例为 Cantera 3.2.0 公开文件与合成进料，先用 chem_compute_campaign_hash_manifest 核实项目相对路径与 SHA-256；实际计算须换成自己的文件、条件和门控状态。10 μs 瞬态不是稳态或实验产率。

```json mcp=chem_compute_campaign_plan_followups case=cantera-project-surface
{"task":{"task_id":"project-surface","task_family":"microkinetics","gate_status":"PASS",
  "handoff":{"cantera_surface":{
    "mechanism":{"path":"mechanisms/methane_pox_on_pt.yaml",
      "sha256":"feb60f8240f890be079b9b9756f4eb588ae4fd91e0b67b8ac58cc959e8c02d89"},
    "gas_phase":"gas","surface_phase":"Pt_surf","expected_site_density_mol_cm2":2.72e-9,
    "temperature_k":950,"additional_temperatures_k":[1000],"pressure_pa":101325,
    "gas_mole_fractions":{"CH4":0.2,"O2":0.1,"AR":0.7},"surface_coverages":{"PT(S)":1},
    "time_s":1e-5,"steady_state":false,"selectivity_products":["CO","CO2"]}}}}
```

Use a self-contained UTF-8 document with one fixed ideal gas, one adjacent ideal surface, explicit local element and species lists, built-in species thermochemistry, and a local reactions list with Arrhenius or sticking rates. File references, extensions, custom tags, anchors and dynamic gas kinetics are unsupported. If blocked, check the digest against the intended revision, check the phase names, or export a self-contained supported model without dropping scientific terms. Compare `reaction_equations` with the source and keep `provenance.mechanism_file_sha256` with the result. A successful run does not establish model validity.

### Cantera bundled surface mechanisms

For the bundled surface mechanisms, read `thermo_temperature_range_k` for the inclusive intersection of the surface and adjacent [phase limits](https://cantera.org/3.1/python/thermo.html). With Cantera 3.1 the ranges here are 300–3000 K for Pt combustion and 200–3500 K for diamond. If blocked, check the requested Kelvin value and select a mechanism with data covering it. These limits alone do not establish kinetic accuracy or convergence.

```json mcp=chem_compute_campaign_plan_followups case=cantera-surface-native
{
  "task": {
    "task_id": "cantera-native", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {
      "cantera_surface": {
        "mechanism": "ptcombust.yaml", "gas_phase": "gas", "surface_phase": "Pt_surf",
        "temperature_k": 900.0, "pressure_pa": 101325.0,
        "gas_mole_fractions": {"CH4": 0.1, "O2": 0.2, "AR": 0.7},
        "surface_coverages": {"PT(S)": 0.5, "H(S)": 0.5},
        "time_s": 0.0001, "sample_times_s": [0.00001, 0.0001],
        "expected_site_density_mol_cm2": 2.7063e-9,
        "steady_state": true, "steady_tolerance_s_inv": 1e-7,
        "selectivity_products": ["CO2", "H2O"]
      }
    }
  }
}
```

To compare product rates, set `temperature_k: 800` and add `"additional_temperatures_k": [900, 1000]` inside the preceding `cantera_surface`. Supply up to 63 distinct additional isotherms per synchronous solve (repeat the reference for the next group) and name gas products in `selectivity_products`. Each [Cantera interface](https://cantera.org/3.2/python/kinetics.html) starts from the same coverages and fixed feed; this is not a temperature ramp. The normal output describes the reference. Inspect `temperature_comparison.conditions` for signed net interface rates (kmol m⁻² s⁻¹), coverages, balance errors and residuals. `rate_ratio_to_reference` compares each product to itself at the reference, at equal elapsed time or after the requested steady solve. A null ratio means unresolved or nonpositive production, an unresolved requested steady state or a numerically unrepresentable ratio. These are model predictions, not measured yields. Fix an invalid reference first; retry failed additional temperatures separately to inspect the full history.

Keep the parent prediction when handing off `temperature_comparison`: its `provenance` gives the Cantera version, mechanism and file hashes, and `standard_state` gives the feed. Read `sampling` before plotting. For each named gas, `gas_flux_status` distinguishes resolved net production from net consumption and unresolved flux (including zero). Neither a positive number below resolution nor a share in a resolved total proves that an individual product is formed. Check `steady.requested` and `steady.status` separately: passing the endpoint residual is not a stability test.

### Cantera 旧温扫归档 · 直接用项目 JSON 画图和分解通量

若已有项目文件，`cantera_rate_plot` 和 `cantera_reaction_flux` 的 `prediction` 都可改填 `{"archive":{"path":"results/scan.json"}}`，无需展开或上传完整预测。支持单份原始预测、成功的单条 `required_followups` 回执或含 `response` 的留存 JSON。只读当前项目相对路径，不执行文件中的请求。

先画图，再将返回的 `required_followups[0].prediction_archive` 原样填入下一次的 `prediction.archive`（含文件和项目根摘要）。已有可信摘要则首次就提供。更换文件或项目后若不匹配，先核对来源，不去掉旧摘要重试。只给路径时首次只标识当前文件；`archive_evidence.original_project_declared=false` 表示无法证明原始运行项目。项目 YAML 仍须单独显式授权。图和通量的预测摘要应相同。

### Cantera 温度扫描 · 哪条反应生成或消耗了 CO？按保存的时间点拆分瞬态净通量

**Fragment:** 将完整 `cantera_surface` 回执 `required_followups[0]` 填入 `prediction`。参考温度可查 `history[].time_s` 中任一实际样本（包括已记录的 0 秒），不需要温度扫描；其他温度仅可查 `temperature_comparison` 的瞬态终时 `transient_horizon_s`，稳态解没有对应的实际终时。通过 `{"cantera_schema":"reaction_flux"}` 查输入。

```json mcp=chem_compute_campaign_plan_followups case=cantera-reaction-flux
{"task":{"task_family":"microkinetics","task_id":"flux","gate_status":"PASS",
  "handoff":{"cantera_reaction_flux":{"prediction":{},"species":"CO","temperature_k":900,
    "time_s":0.0001,"limit":8}}}}
```

从温扫图追溯原因时，复用同一个 `prediction` 对象。按目标物种的 `document.datasets[].points` 遍历有效点，把各点的 `x` 传给 `temperature_k`，把 `prediction.temperature_comparison.transient_horizon_s` 传给 `time_s`（仅瞬态）。逐点核对 `net` 与图中有符号的 `y`，直接读 `contributions[].equation` 和 `reaction_index`，不手填反应号。消耗变快可能来自消耗增加或生成减少；若要判断控速，另查该温度、时刻和进料匹配的扰动记录，不能借用别的温度。

若问“同一产物瞬态净生成为什么变小”，对同一份回执、温度和物种分别查两个已存时刻，核对 `source.prediction_sha256`、`source.denominator_species`（原产物列表，不对本次通量归一化）及单位。比较 `production` 和 `consumption` 的变化。参考温度用 `source.history_index` 对应的已存正逆反应进度速率，不用后续稳态值；其他温度在已存终态复算。两者均用同版 Cantera 和同摘要机理核对覆盖度、温度、压力和固定进料下的瞬时速率，**不积分、不插值**。项目机理须显式重给原 `project_mechanism: {path, sha256}`。按原 `reaction_equations` 的零基 `reaction_index` 查式，不合并同式不同反应。正逆反应进度速率为 f、r，气体反应物和产物系数为 a、b，则生成为 bf+ar、消耗为 af+br，净值为生成减消耗，单位 kmol m⁻² s⁻¹。按生成加消耗降序列出至多 `limit` 项，总数值含省略项。查看 `recorded.raw_rate` 和 `gas_flux_status`；未分辨值不作方向判断。缺条件、版本或摘要不符时不要套用其他机理，回看原记录。分项不等于总收率或速率控制度。

若问“CO 消耗是否都变成 CO₂”，在同一次 `cantera_reaction_flux` 加 `"element":"C"`（也可用机理中的其他元素符号）。`element_balance.phases` 按实际相名列出所有含该元素的物种，包括未列作产物的进料和体相；`species_net × atoms = element_net`。同一保存状态复算，负为消耗、正为生成，表面正值是积累**速率**而非库存。检查全相 `residual`，近零残差不证明单独碳源去向。固定气氛无出口流量，不能据此给收率；缺元素看 `available_elements`，不要用零代替。

### Cantera 前因子扰动 · 复用基线和正负对照估计瞬态灵敏度

用同一入口的 `handoff={"cantera_schema":"rate_sensitivity"}` 查格式。把 `cantera_surface` 三次运行的 `required_followups[0]` 分别放入 `handoff.cantera_rate_sensitivity` 的 `baseline.prediction`、`minus.prediction`、`plus.prediction`。每份并列附原 `project_mechanism: {path, sha256}`，明确授权核对项目 YAML；不按文件名猜测扰动。另给 `species`、三份历史都有的 `time_s` 和 `target`（`net_consumption` 取净速率相反数，`net_production` 取净速率）。

已有项目归档时，三处 `prediction` 可各填 `{"archive":{"path":"results/base-900.json"}}` 一类的独立引用；仍须逐份显式提供 `project_mechanism`。下一次用 `sources.baseline.prediction_archive` 等各自固定文件和项目，不要把基线摘要套在其他组上。

不同温度逐组三份核对。用各组实际 `condition.temperature_k` 而非文件名标温度；只有三份历史都记录了目标时刻才可用，温扫中只有净速率的其他温度不能替代。跨温度比较前确认除温度外 `condition` 一致，核对 `changes`、各自的机理摘要、物种、目标方向、时刻及步长。某温度缺基线或任一侧对照，就标明缺项；不移用邻温响应。

只比较同温压、进料、初始覆盖度的记录。只允许一组正数 A 同步乘 exp(±h)，从文件推断 `changes` 和 `log_step`。三个目标均为可分辨正值时，`sensitivity` 为 (ln r₊ − ln r₋)/(2h)，不重新求解。对照另一组更小步长核查差分稳定性。正反两个单向反应一起改和只改单向不是同一问题；结果仅代表所选参数组对该时刻目标的响应，不自动判稳态控速步。

**哪步消耗了中间体，哪步改变了气相目标速率？** 在 `cantera_rate_sensitivity` 同一请求中加 `"surface_intermediate":"CO(S)"`（替换为机理表面相中的确切物种名），`species` 仍填气相目标如 CO2。无需再传一组预测；查 `sources.baseline.flux`、`sources.minus.flux`、`sources.plus.flux`，按 `reaction_index` 与 `changes` 对应。只回放已存状态，不重新积分。单档也可在 `cantera_reaction_flux` 传同一字段。

先核对 `flux.status` 和 `flux.surface_balance.status` 均为 `evaluated`。前者看气相带符号净速率（消耗目标会反号），后者看表面覆盖分数、生成/消耗/净速率（kmol/m²/s）和各步 `consumption_share`。抵消反应两侧未变的物种，按正、逆方向消耗量之和在所有反应间分配，不按显示条数重归一；无可分辨消耗则份额为空。该份额不是产品收率，更不是速率控制程度。核对三份 `stationarity.within_tolerance`：仅指该采样时刻全表面覆盖度变化及其数值分辨限是否满足记录容差，不套用随后稳态解的结论。缺状态或机理不符时不拼接归因。

### Cantera 温度扫描 · 有限预算只补缺失温度的灵敏度对照

已有一个温度同组完整三份记录时，给原 `cantera_rate_sensitivity` 加 `plan`。从温扫取所需温度，不把内置机理的温扫终点当项目 YAML 对照。按优先顺序列温度，`available` 列出其余已有记录（包括其他温度的完整或部分对照，每份都用上面的 `prediction` 与 `project_mechanism`）。不自动扫描目录。

**Fragment:** 先查参数；补缺计划不执行求解。

```json mcp=chem_compute_campaign_plan_followups case=cantera-missing-temperature-controls
{"task":{"task_family":"microkinetics","task_id":"review-controls","gate_status":"PASS",
 "handoff":{"cantera_schema":"rate_sensitivity"}}}
```

例如 `plan={"temperatures_k":[800,900,1000],"max_solves":3,"available":[]}` 仅适用于除原三份外没有其他记录时。若原三份是 900 K 且 1000 K 也已有三份，务必把后者加入 `available`。读 `temperature_plan.rows`：`recorded` 只表示记录齐备，不表示响应可分辨；`deferred` 表示余量不足以补全该温度。只在获准后将 `proposed` 行的各 `handoffs` 值逐个作为新任务的 `handoff`，保存结果再核对同组同温三份。预算按单温求解次数计算；不自动提交、不补算其他扰动组、不推断稳态。

### Cantera 瞬态时间窗 · 两产物累计净生成量与进料净消耗

**Fragment:** 以已有 `cantera_surface` 的完整 `required_followups[0]` 替换 `prediction`。先查 `history[].time_s`，选择实际记录过的起止秒数。若想从零算起，运行时在 `sample_times_s` 显式保留 0。通过 `{"cantera_schema":"history_window"}` 查输入。

```json mcp=chem_compute_campaign_plan_followups case=cantera-history-window
{"task":{"task_family":"microkinetics","task_id":"window","gate_status":"PASS",
  "handoff":{"cantera_history_window":{"prediction":{},"species":["CO","CO2"],
    "start_s":0.00001,"end_s":0.0001,"formula":"trapezoid"}}}}
```

仅当采用梯形公式时使用。按每一段的实际时差对带符号气相净速率积分，`net_amount_per_area` 单位 kmol/m²；入口已有 CO 时，负值表示该窗内净消耗，不再扣一次进料。仅使用参考温度的瞬态样本，后续稳态解不作为末样本。核对 `sample_times_s` 和 `max_sample_gap_s`；稀疏采样可能漏掉尖峰或反号，应加密复算验证。`integrated_flux_resolution_per_area` 只是对通量分辨率同法积分，不是积分误差界。不能据此推得总产量、收率或转化率。

### Cantera 温度比较：CO 比例升高，单位面积产量也增加吗？同一时间窗核对升温后累计消耗、采样疏密与积分排序

**Fragment:** 两份独立温度的已有预测须各自记录该窗端点；单张温扫的非参考温度终值不能代替历史。用项目内原档，核对机理、相、初始覆盖度与固定进料一致。替换以下路径、物种和窗口；再次复核时分别把返回的两份 `prediction_archive` 用作各自的 `archive` 以锁定项目和文件。

```json mcp=chem_compute_campaign_plan_followups case=cantera-window-sampling
{"task":{"task_family":"microkinetics","task_id":"sampling","gate_status":"PASS",
  "handoff":{"cantera_history_window":{"prediction":{"archive":{"path":"cold.json"}},
    "compare_prediction":{"archive":{"path":"hot.json"}},"species":["CH4","CO","CO2"],
    "start_s":0,"end_s":0.0001,"formula":"trapezoid"}}}}
```

首份与 `sampling_check.second` 各看 `end_net_rate_per_area`（窗末瞬时，kmol/m²/s）和 `net_amount_per_area`（原网格积分，kmol/m²），均带符号。比较 `sampling_check.first_common` 和 `second_common`：只用双方实际采样秒数交集，不插值。`net_amount_order_reversed` 为 true 表示去掉非共同点后两份积分的大小关系反转，不报告确定趋势；false 也不证明积分收敛。未抽稀或差值在通量分辨范围内返回 null，不能当作相等。共同点若只剩两端，尤其不能排除漏峰。需要更密的同窗记录才能检验收敛。相同时间不是相同转化率；对比相同转化率下产物分流，还需各温度下同边界的进出口摩尔流量或封闭体系初末库存，核对反应物转化率及产物分母。

**按目标选温度。** 如果目标是指定时间窗内每平方米多得到多少 CO，先看两份 `net_amount_per_area.CO`，而非比例或窗末速率。两温度窗口相同，平均净速率与累计净量的排序相同；窗末瞬时速率却可能相反。即使 CO 净量下降，只要 CO 与 CO₂ 的总净量降幅更大，CO 份额仍会升高。只比较已测窗口的界面净交换，不推断出口产量、稳态或最佳温度。

**只建议延长未达标的温度，不启动计算。** 在上述单份或两份不同温度的 `cantera_history_window` 中，可选加
`"steady_plan":{"next_time_s":5,"max_total_time_s":5,"max_solves":1,"max_rate_drift_kmol_m2_s":1e-11}`。
数字仅为示例。按输入顺序检查各自**完整历史的最后两个记录点**（不截到积分窗末），同时检查覆盖度残差及其分辨率、所选气相物种的净速率绝对漂移。用记录的覆盖度容差，另由研究者指定漂移容差，单位 kmol m⁻² s⁻¹。
`steady_plan.rows` 中只有 `proposed` 含候选 `handoff.cantera_surface`。它从原始初态重跑至指定绝对时刻，保留旧终点并在延长区间取中点，按完整模拟时长累计预算，不是续算或墙钟时间。须先核对机理版本与来源并获授权；本检查不加载机理。达标不代表唯一稳态；需比较灵敏度时另核正负扰动各自末段和共同观测时刻。

**两种产物的分配：窗末和累计是否不同？** 在上述 `cantera_history_window` 中显式加 `"product_pair":["CO","CO2"]`，两者须为 `species` 中不同的物种；列出的 CH4 不进入分母。各温度及共同采样复核结果的 `pair_distribution` 分列 `instantaneous`（窗末净速率除以两者净速率之和）和 `cumulative`（先各自按实际秒数积分，再除以两者累计净量之和，不平均瞬时份额）。读 `denominator_species`、`denominator`、`denominator_unit` 与 `molar_fractions`。其中任一个净消耗或未超过记录的分辨率，该口径的份额为空，查 `unavailable`，不可当零或改用绝对值。只表示指定两物种间的净摩尔分配，不等同于完整产物选择性、碳收率或进料转化率。

### Cantera 两产物瞬时份额和累计份额画在一起

在上述 `cantera_history_window` 请求中同时设置 `"product_pair":["CO","CO2"],"plot_pair":true`。可用两份温度不同、其他条件一致的归档。取 `required_followups[0].pair_plot.document`，经 `chem_compute_call_tool` 调用 `server="visualization",tool="visualization_scientific_plot"`，在授权的 `project_root` 下用 `operation="save",path="pair.plot.json",document=...` 保存，随后同路径 `load` 重开或 `export` 配 `formats=["svg"]` 导出。

要对照原始量，在同路径单独用 `operation="export",format="csv",output_stem="pair"`，不同时传 `formats`。按 `species` 和 `basis` 读 `numerator` 与 `numerator_unit`，不要把 `plotted_value` 当作产量。图按温度分组，四列只画指定两物种的无量纲净摩尔份额。instantaneous 是末时刻速率份额；cumulative 是全窗净量份额。原分子、分母和各自单位、采样秒数及归档摘要见 `datasets[].source.point_sources`。缺测或未分辨的柱留空，不读作零；`unavailable` 时查原结果。不是转化率，也不证明积分已收敛。

<a id="flow-basis"></a>
### 进出口流量：核对论文的产物摩尔份额、碳基选择性分母与碳缺口

先找论文原式、产物清单和检测范围。实测流量直接按原式复算，不填入 `cantera_rate_plot.prediction`，也不用电子当量代替碳数。稳态下对齐同一系统边界、时间和干湿基准，分别用进出口总摩尔流量乘对应摩尔分数，不能直接相减摩尔分数。每个物种记 `ΔF = F出 − F入`；若有积累，流量差不等于净生成速率。

合成示例（mmol/min，入口→出口）：CO₂ 100→60，CH₄ 10→22，C₂H₄ 0→10。CH₄ 净增是 12 而非 22。三种分母给出不同答案：

用 `chem_compute_campaign_plan_followups` 传 `{"task":{"task_family":"microkinetics","schema":"flow_review"}}` 查看输入。按同一时间窗、边界和单位列出所有已测物种，未测流量不填零。

```json mcp=chem_compute_campaign_plan_followups case=flow-review
{"task":{"task_family":"microkinetics","task_id":"flows","gate_status":"PASS",
 "handoff":{"model":"flow_review","source":"synthetic example","boundary":"reactor, steady interval",
 "unit":"mmol/min","reactant":"CO2","products":["CH4","C2H4"],"species":{
 "CO2":{"formula":"CO2","inlet":100,"outlet":60},
 "CH4":{"formula":"CH4","inlet":10,"outlet":22},
 "C2H4":{"formula":"C2H4","inlet":0,"outlet":10}}}}}
```

查 `required_followups[0]` 的 `listed_molar_share`、`listed_carbon_share`、`listed_carbon_per_consumed_reference` 各自的 `status`、`denominator` 和 `values`（小数，不是百分数）。非含碳产物只参与摩尔份额。`tracked_carbon_in_minus_out` 是全部已测物种的碳流入减流出，含未列入 `products` 的物流。数值可算不表示超过测量误差。

| 口径 | 分母 | CH₄ | C₂H₄ |
|---|---|---|---|
| 所列产物净增摩尔份额 | 12 + 10 | 54.55% | 45.45% |
| 所列产物净增碳份额 | 12 + 2×10 | 37.5% | 62.5% |
| 相对 CO₂ 净消耗碳的比例 | 100 − 60 | 30% | 50% |

无积累时，单程反应物转化率读 `reactant_conversion.fraction`：同一反应物 (入口摩尔流量 − 出口摩尔流量) / 入口摩尔流量，本例 CO₂ 为 40%。入口为零时无定义；负值表示净生成。出口摩尔分数须乘出口总摩尔流量再使用，不能直接代入组成、封闭体系物质的量或固定气相的界面净速率。

**同窗产物量与电荷核算法拉第效率（FE）。** 仅当同一电极、同一方向、同一边界的电荷和产物采集时段一致时，在上述 `flow_review` 的 `handoff` 加如下字段。两组时间均从同一起点计秒；绝对积分电荷用 C，不是电流。以下为合成示例，证据须换成实际来源。

```json
{"faradaic":{"collection_window_s":[10,70],"charge_window_s":[10,70],
 "absolute_charge_c":34734.7195643916,"charge_source":"synthetic integrated cathodic current",
 "amount_basis":"window_mean_flow","amount_source":"synthetic 60 s mean, no accumulation",
 "electron_equivalents":{"CH4":8,"C2H4":12},"electron_source":"overall CO2 reduction half-reactions"}}
```

`constant_flow` 或 `window_mean_flow` 用出口减入口的恒定或时段平均流率乘时长，并按原单位换算 mol；不可代入单个瞬时值。内标重建仅用恒定流率。手填电荷配合 CSV 时，还须在 `faradaic` 内重复同一 `condition_id`。若已有独立净量，把 `amount_basis` 改为 `net_amounts_mol` 并给 `net_amounts_mol:{"CH4":0.012,"C2H4":0.01}`，不再积分。无同窗依据时省略 `faradaic`，不要虚构流量或做机理判定。

读 `faradaic.efficiency_fractions`（小数）：各项为 zFΔn/|Q|，按实际进料计总电子数，不按末步计。本例合计 60%，不是将已列产物电子当量归一成 100%。`charge_minus_signed_products_c` 是有符号差额；漏测、超额和净消耗查 `warnings`、`signed_fractions`，不截断、不把缺口分给某产物。负净量不报正 FE；不匹配或零电荷时保留原流量核算。

<a id="batch-current"></a>
### 法拉第效率 FE 下降但产物速率或生成速度不变：换电位或电极面积后，比较 CO 和 H2 等气液产物的分电流与电流密度变化

已有两份含电流曲线核算的批次回执，直接用下文 `--currents`。若每个条件各有液相净量和气相进出口的两份回执，在本 Skill 目录一次读取四份，不必手拼两次 `--phases`：

```bash
python3 -B scripts/check_batch_windows.py --currents liquidA.json gasA.json liquidB.json gasB.json
```

同一条件共用一份电荷。两组按同边界、时窗、参比、极性、产物名、收集相与电子数对齐；须自行确认物种身份及回收口径。若同物跨相，仅在按下文分别核实后加 `--disjoint proofA.json proofB.json`（无重叠的那组填 `-`）。

对照 `first`、`second` 和 `second_minus_first`。先看 `net_rate_mol_s` 和 `mean_a.products`（窗均分电流幅值差，A），再看 `efficiency_fraction`（FE 差，乘 100 为百分点）。相同电子数下，若 CO 分电流仍为 3.216 mA 而总电流幅值从 15 升至 25 mA，CO 的 FE 由 21.44% 降至 12.86%，不表示其生成变慢。不要用合计 FE 代替单产物 FE。缺测不算零，净消耗不算生成；气液合计的 `mean_a.signed_gap` 是扣除已测净生成的余差变化，不能指定为某个副反应。只有每组两相面积记录一致、两组面积基准相同时才比较 `mean_a_per_cm2`，与绝对分电流分开报告。

只有产物净量表和 A 或 mA 电流表时，先查批次输入，再按下文两表格式逐条件读回，并分别保存完整结果。

```json mcp=chem_compute_campaign_plan_followups case=batch-current-schema
{"task":{"task_family":"microkinetics","schema":"flow_review"}}
```

**恒电位批次电解：仅有净产物量和同次总电荷。** 不填反应物、入口/出口流量或稳态，按批次 ID 选取一个电极、同一电流方向的记录。以下合成示例中 CO 初始已有 3 µmol，终量 23 µmol，表中只填净增 20；若初量、补加或取样损失未知，不能拿终量代替净量。空白或缺行表示缺测，不是 0。每次批次电量按 C 只计一次。

```csv
condition_id,boundary,species,net_amount,unit,potential_v,potential_scale,collection_start_s,collection_end_s,charge_start_s,charge_end_s,absolute_charge_c,charge_source
run1,cathode,CO,20,umol,-0.4,RHE,0,600,0,600,10,q1
run1,cathode,H2,5,umol,-0.4,RHE,0,600,0,600,10,q1
```

```json
{"model":"flow_review","mode":"batch_net_amounts","source":"synthetic electrolysis","boundary":"cathode",
 "unit":"umol","products":["CO","H2"],"flow_table":{"path":"batch.csv","condition_id":"run1"},
 "faradaic":{"charge_from":"flow_table","amount_basis":"net_amounts_mol","amount_source":"synthetic inventory change, CO baseline removed",
 "electron_equivalents":{"CO":2,"H2":2},"electron_source":"CO2 to CO and proton reduction"}}
```

以上为 `handoff`；`net_amount` 使用表中声明的物质的量单位，`net_amounts_mol` 是换算后的口径，不是流率。逐次复用 `flow_table.sha256`，检查 `missing_products`；部分缺测时只核算已报项，不对余项归一化。

**哪个电位更好？** 分批列出电位、参比及 `faradaic.source.collection_window_s`，按产物并列 `faradaic.efficiency_fractions`（电荷利用比例）和 `faradaic.window_mean_net_rates_mol_s`（带符号净量除以本批采集时长，mol/s）。高 FE 不一定净生成更快。负值表示净消耗，缺测不填零。窗口不同要注明，不能直接归因于电位；不是瞬时或稳态速率，也未按面积归一。

**哪些产物贡献了电流差？** 对同一电极方向、同一产物与电子计量，逐条件读 `faradaic.window_mean_current`。总电流幅值 `total_magnitude_a` = |Q|/Δt，分电流幅值 `partial_magnitude_a` = zFΔn/Δt（A），不要将累计 FE 乘末点电流。分别作差，保留 `charge_minus_signed_products_c` 和对应的 `signed_charge_gap_per_s_a`，不把差额指认为某个副产物。缺测、净消耗不列为产物分电流；净消耗仍在有符号差额中，此时不能只加正项对账。

若有同窗恒定电极面积，在 `faradaic` 加 `"electrode_area":{"cm2":2,"basis":"geometric","source":"实测暴露面积的记录依据"}`，读 `partial_magnitude_a_per_cm2` 和 `total_magnitude_a_per_cm2`。只有面积定义一致才能比较密度，缺面积时保留 A，不默认为 1 cm²。输入仍为总电流而非电流密度。分电流是按所报净产量折算的窗口平均值，不证明哪个基元反应控速。

**直接对比两个已存电流条件。** 在本 Skill 目录，传入两份含 `current_trace` 和 `window_mean_current` 的批次成功回执（完整返回、含 `response` 的归档或 `required_followups[0]`）：
```sh
python3 -B scripts/check_batch_windows.py --currents first.json second.json
```
两次必须为不同条件 ID 和电荷记录，边界、相对采集窗、参比、极性与产物电子数一致。脚本只读回执，不重积分、不重验 CSV，保留归档摘要供溯源。核对 `first`、`second` 的电位、面积和缺测项，读 `second_minus_first.mean_a` 的总幅值差、逐产物差和带符号缺口差，另看 `charge_gap_c`（C）。`mean_a_per_cm2` 是各自除以对应面积后再作差，可能与电流差反向；面积缺失或定义不一致则不比较密度。未测或净消耗的分电流差是 `null`，实测为零才参与作差。实测物种集不同不比较电荷缺口。条件同时变化时不能单独归因于电位。

**全程长度不同，只比较共同的实测段？** 两次核算各自传入 `faradaic.electrode_area`（例 `{"basis":"geometric","cm2":2,"source":"实测暴露面积记录"}`），按下文 `split_sample_s` 取得分段回执。若两次计时起点含义相同且都记录了 0–600 s 这一整段，运行 `python3 -B scripts/check_batch_windows.py --currents first.json second.json --window-s 0 600`。只选精确匹配的已存段，不切分或拼接；缺段均值需回到原表核算。若 `second_minus_first.efficiency_fraction` 为正而同一产物的 `mean_a_per_cm2.products` 差为负，即电荷利用率上升但单位面积分电流下降；取舍取决于研究目标，不据此认定最佳电位。

**FE 和总速率相同，单位面积产率也相同吗？** 此处产率指窗均净生成速率，不是收率。用上面的 `--currents`，先核实两份 `current.electrode_area` 的面积值、定义及来源。几何暴露面积（geometric）不能和电化学活性面积（ECSA）直接作差，也不能仅因单位同为 cm² 就互换。两组面积定义相同且各组气液记录一致时，读 `first`、`second` 和 `second_minus_first` 中的 `net_rate_mol_s_per_cm2`（mol·s⁻¹·cm⁻²），查看 `second_minus_first.area_basis`。各自净速率先除以各自面积，再作差。例：600 s 内都净生成 10 μmol CO，几何面积由 2 换至 8 cm²，则 8.33 降为 2.08 nmol·s⁻¹·cm⁻²；不能据此判断本征活性。净消耗保留负号，未测差值为空，缺面积或口径不一只比较总速率。

**先列出批次条件 ID。** 如果只有表格，沿用上述 `handoff` 的模式、来源、边界、单位及目标产物，改用 `"flow_table":{"path":"batch.csv","operation":"list_conditions"}`，不填 `faradaic` 或 `batch_replicates`。按原表顺序核对 `conditions` 的电位、标尺、采集与电荷窗口、`missing_products`、`issue` 和原始记录号。检查 `duplicate_charge_sources`，同一电荷记录不能计为两次实验。清单不核算 FE、不自动分组。确认后用返回的 `path`、`sha256` 和选定 `condition_id` 替换查询操作，再按上例填写核算依据。

**只有电流曲线，没有积分电量？** 批次净量表保留到 `collection_end_s` 为止，去掉最后四个电荷列。在 `flow_table` 中加 `"current_trace":{"path":"current.csv","polarity":"negative","alignment_source":"同一电极、同一时钟、还原电流为负的实验记录依据"}`。清单和按 ID 查询均可用，单批核算仍用上例的 `faradaic.charge_from="flow_table"`。电流表例如：

```csv
condition_id,boundary,time_s,current,current_unit,charge_source
run1,cathode,0,-10,mA,q1
run1,cathode,200,-20,mA,q1
run1,cathode,600,-15,mA,q1
```

同一批次总电流单位固定（A、mA、uA 或 µA），时间为同源秒数、严格递增，采集两端必须实测。按实际间隔做有符号梯形积分，正向用 `positive`，负向用 `negative`。只对声明方向一致的单向窗口使用电荷幅值；换向、缺端点或仅有电流密度时不要猜测。检查 `flow_table.current_trace` 的 `signed_charge_c`、`max_sample_gap_s` 和 `sha256`，再次查询时锁定两表摘要。采样间的变化及积分误差未知。

**液相取样和气体进出口共用一条电流记录。** 同一电解分别调用 `flow_review`：液相用下文库存法；气相用 `mode:"flow"`，在进出口绝对摩尔流量表增加 `potential_v,potential_scale,collection_start_s,collection_end_s`，不再填四个电荷列。两次均用 `faradaic.charge_from="flow_table"`、相同的 `condition_id` 及 `flow_table.current_trace`，第二次锁定第一次返回的电流表 SHA256。气相用 `window_mean_flow` 或 `constant_flow`，须有校准、同窗且无气相积累的依据。质谱相对峰面积、末点读数不能代替平均绝对流量。

核对同电极边界、时间原点、采集窗、电位及标度、电流表摘要、极性、`charge_source` 和积分电量一致，且两相产物无重复归属。对已测净生成项合并 `signed_charge_c`，总 FE = 合计产物电荷 / **一次**实测 |Q|，未归属 = |Q| − 合计产物电荷；分电流逐项读 `window_mean_current.partial_magnitude_a`。不要相加两次总电流或两个单相缺口。缺测、净消耗或相间重复捕集时先分列，不声称完整闭合；跨条件比较须使用相同产物范围。

**两相回执只计一次电荷。** 在本 Skill 目录按液相、气相顺序执行（逐条件一对，接受完整返回、含 `response` 的归档或 `required_followups[0]`）：
```sh
python3 -B scripts/check_batch_windows.py --phases liquid.json gas.json
```
仅使用上面同次电流曲线形成的两份回执，不重新积分。读 `products` 的逐相净量、电子数、FE 分数和平均分电流幅值（A）。`total_listed_efficiency_fraction` 仅指所列产物，遇缺测或净消耗为 `null`；`measured_formation_fraction` 只小计实测净生成项。相应 `charge_minus_measured_formation_c` 为一次实测电荷减去该小计对应电荷，负数表示超额，不归一。条件、窗、参比、电流来源或摘要不符及重复物种均不合并。先核实两表名称指代、转移与捕集边界，脚本不能识别所有同物异名、验证校准或排除跨相重复计量。

**同一产物气液两相都有读数。** `--phases` 比对原名、数字下标、末尾相态标记 `(aq)/(l)/(g)` 及气相记录的分子式。例如液相 `CO(aq)` 与气相 `carbon monoxide`（`formula=CO`）会提示可能重复。此时退出码非零，标准输出 JSON 的 `phase_products` 保留两相原名、净量、各自 FE 和分电流，`possible_overlaps`、`amount_sources` 用于核实，合计与缺口留空。分子式相同不是同一物质的证明，名称不同也不能证明独立。检查气体计量点在捕集前还是捕集后、液相是否已含这部分回收量；只有独立边界的增量可相加，已回收并计入液相的量不能再按上游气体全量计一次。不要改名绕过核查。

**已独立核实同物种、两个互不重叠的收集端。** 仅在有物种鉴定和分开计量依据时，用首次 `--phases` 返回的 `pair_sha256` 绑定这两份回执。另备 `evidence.json`，例如（合成示意，替换为实际依据）：

```json
{"pair_sha256":"首次输出的摘要","species":"CO","liquid_product":"CO(aq)","gas_product":"carbon monoxide",
 "identity_source":"两端 CO 标样与鉴定记录","liquid_collector":"阴极液库存","gas_collector":"独立出口气",
 "disjoint_source":"管路和采样记录确认出口气未回收至液相，液相只计溶解库存净增"}
```

在本 Skill 目录运行 `python3 -B scripts/check_batch_windows.py --phases liquid.json gas.json --disjoint evidence.json`。一次只确认一对原名；保留 `phase_products` 和 `declared_disjoint`，合计只用 `products`，切勿再次叠加分项。两端须均有净生成读数、同一电子计量，其他重叠必须先澄清。工具核对声明与回执的一致性，不代替化学鉴定或管路核实。若已有捕集回流、物种归属或缺测未核实，保留首次分项，不声明互斥。

**多次取样、补液后怎样从浓度得到净量？** `batch_net_amounts` 默认读净量；已有下列格式的浓度记录时，可选用液相换算。按 [电催化 EC12](../../chem-electrocatalysis/references/decisions.md) 在同一液相边界、同一时间窗先核算：

`净量 = 终浓度 × 终体积 − 初浓度 × 初体积 + Σ(取样浓度 × 取样体积) − Σ(补液浓度 × 补液体积)`。校正稀释后用 mM × mL 得 µmol。各次先取样再补液，默认终态按最后一次取样前的实测库存记，勿再加该次样品。

合成对照：0 s 均为 10 mL、1 mM 甲酸根；200 s 在混匀后取样，样品为 2 mM；600 s 读终态。假设无其他跨界交换。

| 情形 | 取出 | 补入 | 终体积 × 终浓度 | 净量 (µmol) |
|---|---|---|---|---|
| 仅有初始背景 | 无 | 无 | 10 × 3 | 30 − 10 = 20 |
| 取样 | 2 mL | 无 | 8 × 3.25 | 26 − 10 + 4 = 20 |
| 取样后补液 | 2 mL | 1 mL、1 mM | 9 × 3 | 27 − 10 + 4 − 1 = 20 |

第三行单独沿用上面 `run1` 的电流表示例，净量表为：

```csv
condition_id,boundary,species,net_amount,unit,potential_v,potential_scale,collection_start_s,collection_end_s
run1,cathode,HCOO-,20,umol,-0.4,RHE,0,600
```

把批次示例的 `products` 换为 `["HCOO-"]`、`electron_equivalents` 换为 `{"HCOO-":2}`，在 `electron_source` 声明 CO₂ 还原为甲酸根，在 `amount_source` 保留浓度、体积和取补液记录。梯形积分得 −10 C，对应净量 FE 约 38.59%。这三行是核算对照，不是三次独立电解。必要体积或浓度缺失时留空，不假定恒容或补液不含产物；跨膜、逸散或副反应未核实时，不能据液相净量推断总生成量。

### 电解取样损失已校正：电流曲线和累计产量怎样比较各段法拉第效率 FE？

**Fragment:** 用 `chem_compute_campaign_plan_followups` 的 `task={"task_family":"microkinetics","schema":"flow_review"}` 查 `$defs.CumulativeNet` 的两张 CSV 表头。若只有曲线截图，先索要带单位、同一时钟的原始电流点。下例只演示合成数据，替换项目路径、产物、电子计量和来源，任务门须来自已验收记录。

```json mcp=chem_compute_campaign_plan_followups case=batch-cumulative-current
{"task":{"task_family":"microkinetics","task_id":"corrected","gate_status":"PASS",
 "handoff":{"model":"flow_review","mode":"batch_net_amounts","unit":"umol","source":"synthetic recovery",
 "products":["CO"],"boundary":"cell","flow_table":{"path":"corrected.csv","condition_id":"one","split_sample_s":"all",
 "cumulative_net":{"basis":"sampling_corrected_net_generation","correction_source":"synthetic: initial and additions excluded, withdrawals counted once"},
 "current_trace":{"path":"current.csv","polarity":"negative","alignment_source":"same synthetic cell and clock"}},
 "faradaic":{"charge_from":"flow_table","amount_source":"synthetic corrected series","amount_basis":"net_amounts_mol",
 "electron_equivalents":{"CO":2},"electron_source":"CO2 reduction to CO"}}}}
```

`current.csv`：

```csv
condition_id,boundary,time_s,current,current_unit,charge_source
one,cell,0,-100,mA,decay-synthetic
one,cell,50,-90,mA,decay-synthetic
one,cell,120,-60,mA,decay-synthetic
one,cell,180,-45,mA,decay-synthetic
one,cell,300,-30,mA,decay-synthetic
one,cell,400,-15,mA,decay-synthetic
one,cell,600,-5,mA,decay-synthetic
```

`corrected.csv`：仍用单批 `batch_net_amounts`、`current_trace` 和 `faradaic.charge_from="flow_table"`。只有原记录明确扣除初始及补入产物、此前取走量已计一次时，才在 `flow_table` 设置 `"split_sample_s":"all"` 和 `"cumulative_net":{"basis":"sampling_corrected_net_generation","correction_source":"实际的取样修正依据"}`，不同时传 `liquid_inventory`。不要把浓度、单次取样量或累计 FE 填入此列。

```csv
condition_id,boundary,species,time_s,cumulative_net_amount,unit,potential_v,potential_scale,collection_start_s,collection_end_s
one,cell,CO,0,0,umol,-0.5,RHE,0,600
one,cell,CO,120,20,umol,-0.5,RHE,0,600
one,cell,CO,300,44,umol,-0.5,RHE,0,600
one,cell,CO,600,55,umol,-0.5,RHE,0,600
```

每行重复同一全程起止秒数，同一物种按时间严格递增，起点须有明确的累计零基准。多物种共用时点，缺测留空；每个时点都须有同钟电流。上例逐窗增量为 20、24、11 µmol，分段 FE 分别为 38.59%、60.54%、49.95%，不是相邻累计 FE 的差。查 `flow_table.sample_intervals.windows[].cumulative_readings` 的原行号与首尾值；用 `sum_of_intervals_mol`、`amount_residual_mol` 和 `signed_charge_residual_c` 复核分段和减全程值。缺读数时相邻差留空，该产物不报加和或残差，不能把缺项当作闭合。全程 FE 用末次累计净量与全程电荷单独算，不平均各段 FE。没有取样校正依据时先核实记录，或用下述库存表。

**旧回执直接导出各段 FE、每段净量与小时速率。** 在本 Skill 目录、已加载项目 Python 包的环境中，将已保存的 `split_sample_s="all"` 成功回执（累计净量或液相库存）传入：

```bash
python -B scripts/check_batch_windows.py --intervals-csv reply.json > intervals.csv
```

每行对应一个时段的一种产物。比较 `fe_percent` 和 `mean_net_rate_umol_h`，后者是窗口平均净速率换算为 µmol/h，并非实测整小时产量。窗口净量为 `interval_net_mol`，勿拿 `cumulative_net_mol` 当本段量。未测留空，净消耗保留负速率，FE 缺口看 `fe_unavailable`。同窗多产物共用同一电荷，不重复相加。这是一次实验的相邻窗口，不是独立重复；只核对回执内部一致性，不读取或验证原始 CSV。

### 直接读取取样、补液记录：浓度和体积换算净量

前述甲酸根对照的第三行不必先生成净量文件。把甲酸根示例的 `flow_table.path` 指向以下项目 CSV，加 `"liquid_inventory":"initial_sample_refill_final"`，保留 `current_trace`、顶层 `unit:"umol"` 及甲酸根核算依据。若已有手填电荷而非电流表，则各行照常附上四个电荷列，不传 `current_trace`。

```csv
condition_id,boundary,species,event,time_s,volume_mL,concentration_mM,potential_v,potential_scale,collection_start_s,collection_end_s
run1,cathode,HCOO-,initial,0,10,1,-0.4,RHE,0,600
run1,cathode,HCOO-,sample,200,2,2,-0.4,RHE,0,600
run1,cathode,HCOO-,refill,200,1,1,-0.4,RHE,0,600
run1,cathode,HCOO-,final,600,9,3,-0.4,RHE,0,600
```

`initial/final` 填两端液相总体积，`sample/refill` 填实际转移体积和其中的浓度。仅用已校正的 mM、mL、s；确认记录完整、混匀、体积变化仅来自所列取补液，所有物种有相同操作记录。此模式同一时刻仅允许先取后补，端点不得重复列取样。按 `list_conditions` 查各批的 `issue`，再按 ID 复核：`flow_table.net_amount_rows` 即传给 FE 的净量表行，不写文件。无法从表内发现未记录且体积相抵的转移。

**终量记录的是末次取样后的余液？** 仅此时改用 `"liquid_inventory":"final_after_sample"`。在终点时刻依次列一行 `sample` 和一行 `final`，分别填末次取出量与取后余液体积，同一混匀液的浓度必须一致。例如 600 s 取前 10 mL、2.2 mM，取走 1 mL 后余 9 mL，终点贡献为 1 × 2.2 + 9 × 2.2 = 22 µmol。若直接记录取前 10 mL，则用原模式只列 `final`。这是同一份库存的两种记法，不能合并为独立重复；补液浓度未知时不能填零。

**一次电解，哪段产率和 FE 更高？** 若手头是一整次的原始液相取补液表和电流表，两表保留同一个 `condition_id`、同一起点的秒轴，分界点必须同时有实测 `sample` 和电流。沿用上述单批 `flow_review`，在 `flow_table` 中加 `"split_sample_s":200`（按实际取样秒数替换），同时给 `liquid_inventory` 和 `current_trace`。一次调用即可，不必复制时间点或手拼三批。体积仅随记录的取补液变化；分界库存以混匀取样前浓度乘当时总体积计。分界取出与随后补入都在后段计一次，不能再把全程净量当后段产量。

在 `required_followups[0].flow_table.sample_intervals` 对照 `early`、`late` 和 `late_minus_early` 的净量（mol）、`window_mean_net_rates_mol_s`（mol/s）和 `efficiency_fractions`（差值乘 100 为百分点）。分段独立积分，不相减累计 FE；时长不等时比较净速率而非净量。全程值仍在原 `faradaic`。净消耗不报正 FE，零电荷不算 FE，缺测不填零，电荷差不归给未知产物。仅代表所记液相边界，不包括未计气相或跨膜转移。没有分界取样或同刻电流时不要插值；若已有分段档案则用下述复核。

**两个电位的电解时长、取样安排不同？** 若两次从同一实验起点计时，在各自的条件 ID 下用相同的实测分界秒数，核对两份 `early.window_s` 完全一致后再比较。读该段 `signed_charge_c`（C）及 `window_mean_current`：`total_magnitude_a` 是电荷幅值除以段长，`partial_magnitude_a` 是各已测净生成产物的窗均等效分电流（A）。别用全程 `faradaic.window_mean_current` 或末点读数代替，也别把缺项当零。若缺共同分界，需补该时刻的取样库存及电流记录。

**连续多次取样，怎样一次看相邻时段和累计量？** 将同一请求的 `flow_table.split_sample_s` 改为 `"all"`。读 `flow_table.sample_intervals.windows`，按所有中途实测 `sample` 时刻切分；单独补液不是分界点。每段取样前库存是前一段的终量和下一段的起量，分界取样、补液归入后段。若采用 `final_after_sample`，最末次取样归最后一段，余液为终量，不再生成零长窗口。电流表缺任一分界时刻则不拆分，不均分、不插值。

逐段用 `inventory_umol` 核对 `net = final − initial + sampled − refilled`（均为 µmol 物质的量，非体积），并检查 `end_record` 对应的原始样品。每段净量和电荷读 `net_amounts_mol`、`signed_charge_c`，从全程起点至该段末的累积读 `cumulative_net_amounts_mol`、`cumulative_signed_charge_c`；末段累计须与全程同口径相符。分段 FE 用本段净量和电荷，不是累计 FE 的差。未测组分见 `missing_products`，不要填零。

**画分段净速率和法拉第效率，保留可重开的来源。** 在 `split_sample_s="all"` 的 `flow_table` 里另加 `"sample_plot_species":"HCOO-"`，替换为 `products` 中一个原名。一次读取两表，取 `required_followups[0].sample_plots` 下的 `net_rate.document` 和 `fe.document`。两图共用时间轴（s）；纵轴分别为带符号的窗均净速率（nmol/s）和 FE（%），不叠成同一量纲。横线跨度代表实际采集时长，两端不是两次观测。缺测留空，零电荷或净消耗不画 FE，`status=unavailable` 时不报告趋势。

分别把这两份原始 `document` 交给 `visualization_scientific_plot`（经 `chem_compute_call_tool`、`server="visualization"`），指定授权的 `project_root`、`operation="save"`，用不同 `path` 如 `rate.plot.json`、`fe.plot.json`。同路径用 `operation="load"` 重开，`operation="export",formats=["svg"]` 导出。保留 JSON：`datasets[0].source.source_ref` 含两表摘要，`analysis_input_identity.electrolysis` 留有工况和电子数来源，`point_sources` 一段一条，含原值、单位换算、取补液收支、电荷和警告。重开不重新校验原表或重算，不把同一次电解的时段当独立重复。

<a id="verify-sample-plot"></a>
### 这张分段图还是当前数据吗？取样量修订后核对时段结论、速率与 FE

先用 `chem_compute_call_tool` 在授权项目重开旧图。它只说明图档可读，不说明数据仍有效。请替换路径：

```json mcp=visualization_scientific_plot case=recorded-sample-plot
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{"project_root":"/path/to/project","operation":"load","path":"rate.plot.json"}}
```

在本 Skill 目录使用装有 Chem Compute 的 Python。以下命令只读取显式提供的文件，不自动访问图内路径。

```sh
python -B scripts/check_batch_windows.py --plot /path/to/project/rate.plot.json
```

脚本也接受上一步保存的 `result`。核对输出中的项目相对路径确为本次允许复核的两表后，将输出 JSON 原样作为 `chem_compute_campaign_plan_followups` 的参数在同一项目调用。保留两份 SHA256，不能去掉摘要或只看文件名；不要复用过去的回复。将**本次**完整返回另存为 `reply.json`，不要覆盖原图，再运行：

```sh
python -B scripts/check_batch_windows.py --plot /path/to/project/rate.plot.json reply.json
```

`matched` 表示和所给回执重建的图完全一致；`liquid_changed` / `current_changed` 表示相应表摘要已变（遇首个不符即停），`source_missing` 表示找不到源文件，不能据此判断表中数据；其他失败也不宣称已验证。两表相符但 `figure_differs` 时查 `points_match`、`evidence_matches`，区分端点变化与样式、标注或处理版本差异，不自动判定改动原因。旧图仍可作历史记录；只给 SVG、缺来源或无法确认回复时效均不足以验证当前数据。

**改了一行取样量，哪些时段要更新？** `liquid_changed` 只说明原图绑定的是旧表。保留旧图、旧表与原回复，不覆盖、不取消摘要锁定。若已确认修订，基于上一步生成的参数**另建**核算：换新 `task_id`，将 `flow_table.path` 和 `sha256` 指向已核实的新表和新摘要，其余条件、物种、计量及电流表摘要保持不变。先查体积闭合；只改取出体积却无法与实测终体积相符时，核查取补液及终量记录，不自动补齐。不要将新回复交给旧图的 `--plot` 冒充同源验证。

对照新旧 `flow_table.sample_intervals.windows`，按同一时间原点的 `window_s` 对齐，不按行号。先核对每段电荷、边界、参比、物种和电子数，再分列净量、窗均速率、FE 与 `cumulative_net_amounts_mol` 的变化。未配对、缺测、净消耗的 FE 不作差。没有旧回复时，仅就旧图 `source.point_sources` 中可核实的窗口和指标比较。时间分界若已改变，不宣称逐段可比。

例如合成甲酸根记录，600 s 取 1 mL，取前有 10 mL。样品浓度由 2.2 修正为 2.8 mM，取前库存增加 6 µmol，取出量增加 0.6 µmol。故截至 600 s 的该段净量增加 6 µmol，紧接一段减少 5.4 µmol。之后若库存及转移记录不变，后续各段净量和 FE 不变，但累计净量仍多 0.6 µmol。新图另存；一张图需要更新，不等于每个时段的数值都变了。

**哪段净生成最快，哪段 FE 最高？** 对同一产物分别从 `windows` 的 `window_mean_net_rates_mol_s` 和 `efficiency_fractions` 比较，报告各自的 `window_s`；零电荷时没有 FE，不能把仍能计算的库存变化归因于电流。净消耗保留负号，不当作生成；缺项和 `null` 不参加比较，有缺测只报告可核算段内的最高值。查看超额电荷等警告，不能用异常值推荐运行条件。

仅在 `split_sample_s="all"` 时，取补液操作及体积完整但个别浓度空白，可查 `flow_table.missing_concentration_records` 和每段 `missing_products`。取样浓度缺失影响分界两侧，补液浓度缺失影响计入补液的时段；有完整起止库存的后续段仍可核算，但该物种累计量不从零重启。缺体积、非法数值或时间错位仍需先补正。

**只算最后一段电解新生成了多少？** 同一实验分前段、后段、全程三个 `condition_id`，在液相表和电流表中按相同 ID、原始时间轴和实际窗口对应，保留同一 `charge_source`，逐段查而不用 `batch_replicates`。若分界时取样，前段按 `final_after_sample` 记取出量和余液。后段 `initial` 直接接余液（同一时间、体积、浓度），不再扣样；全程只把这次取样记一次为中途 `sample`。若终点未再取样，后段和全程用 `initial_sample_refill_final`。入口按 ID 独立核算，不自动核对跨段带入。

例如 600 s 余液 9 mL × 2.2 mM，900 s 为 9 mL × 3.2 mM，中间无转移，后段净增 9 µmol。误填起始浓度为零会得到 28.8 µmol，单段体积仍闭合。用全程独立核对净量与电荷：若前段 20 µmol、−9 C，后段 600/700/900 s 的电流 −10/−30/−20 mA 积分得 −7 C，则全程应为 29 µmol、−16 C。二电子产物后段 FE 为 24.81%，全程为 34.98%；不用末点电流乘时长，也不平均各段 FE。

**不用抄数复核三个已存窗口。** 在本 Skill 目录，用已获授权的两份原始 CSV 和三个 `flow_review` 成功回执（完整返回、含 `response` 的归档或 `required_followups[0]`）按前段、后段、全程顺序执行：
```sh
python3 -B scripts/check_batch_windows.py liquid.csv current.csv early.json late.json whole.json
```
只读比对两表摘要、记录号、相邻窗口及共同电极边界、电位、参比、产品电子数、电流方向与电荷来源。各回执须来自同一对文件，所列产物均有净量。看 `same_volume_and_concentration` 和 `carry_gap_umol`（后段初库存减前段末库存）；`same_outer_stocks_and_transfers` 另核全程两端及取补液记录，不含分界库存。净量和带符号电荷差均为两段之和减全程；误把上述带入写成零时分别为 +19.8 µmol、0 C，库存差为 −19.8 µmol。差值需结合测量精度判断。此复核不重积分、不重算 FE，不能证实原始记录真实完整，也不能排除三份记录共同遗漏、跨膜损失或副反应。

**同一电位重复电解，取平均还是合并电荷？** 若另有独立电解 `run2`、`run3`，在上述批次 `handoff` 加 `"batch_replicates":{"additional_condition_ids":["run2","run3"],"evidence":"独立电解，温度、pH、进料、电极与采集协议一致的记录依据"}`。主批次已计入；同文件、同边界、相同电位和标度、相同相对采集窗口才比较。每批 `charge_source` 用单次积分记录的唯一来源标识，不用共用仪器名或同一电解的多次进样。不同标识本身不能证明独立。

读 `batch_replicates.products`：每次实验等权用 `arithmetic_mean`，全部所采电荷的总体效率用 `pooled_efficiency`（产物对应电荷之和除以实测电荷之和）。按产物核对 `included`、`excluded` 及 `runs` 的警告，缺测不填零且不计该次电荷。负净量或不足两次有效读数不报该产物的合并效率。未指定不自动分组。

仅当全部重复共用相同面积值、定义和依据时传 `faradaic.electrode_area`，核对 `batch_replicates.shared_electrode_area`。若各次面积不同或不明，勿用主批次面积代填；逐次核算，不混合几何面积和 ECSA。每个产物的 `arithmetic_mean`、`sample_sd`、`observed_range` 是有效重复的等权 FE（分数），其下 `partial_magnitude_a_per_cm2` 的同名字段是同组窗均分电流密度幅值（A/cm²）。逐次值见 `runs`。样本标准差按 n−1 计算，范围为观测最小值和最大值，均非置信区间。不同电位分别查询，不根据范围重叠宣称等效或选出最佳电位。

连续流多温项目 CSV：把前文进出口流量示例的 `species` 整项替换为 `"flow_table":{"path":"flows.csv","condition_id":"cold"}`。UTF-8 表头 `condition_id,temperature_k,boundary,species,formula,inlet,outlet,unit`，可加 `internal_standard` 列（每行重复内标物种名，内标流量也占一行）。同一条件每物种一行，流量须为已换算的绝对摩尔流量，不接受峰面积或组成代替。查另一条件时复用返回的 `flow_table.sha256` 填入请求的 `flow_table` 并换 ID；逐组核实温度、边界、单位、进料、干湿基准、所测物种及内标。内标流量不等或缺失时 `standard_check` 提醒复核，数值仅按原表试算，不自动缩放或断言温度效应；相等也不证明已校准。

只有入口**绝对摩尔流量**和出口摩尔分数时，须有独立依据确认稳态、同边界惰性内标守恒（无补加、损失或积累）。在同一 `flow_review` 增加如下字段；所有物种把 `outlet` 改为 `outlet_mole_fraction`，CSV 还必须带相同的 `internal_standard` 列。示例证据仅适用于合成数据，实际需提供自身依据。

```json
{"outlet_reconstruction":{"internal_standard":"Ar","inlet_basis":"wet","outlet_basis":"wet",
 "composition_basis":"full_stream_mole_fraction","conservation":"inert_no_addition_loss_or_accumulation",
 "evidence":"合成稳态对照：Ar 无反应、无旁路、无库存变化"}}
```

`outlet_reconstruction.outlet_total` = 内标入口流量 / 内标出口摩尔分数，按所声明的全干气或全湿气口径。允许只列部分物种，但分数必须相对全流（0–1），不可按检测到的子集重新归一化。内标进出相等是计算前提，不是独立验证。质量分数、峰面积、基准不一致、内标守恒不明均不能直接使用；先补齐校准和基准证据。

**多电位流量表已带同次电荷。** 在上述流量 CSV 增加 `potential_v,potential_scale,collection_start_s,collection_end_s,charge_start_s,charge_end_s,absolute_charge_c,charge_source`。同一 `condition_id` 各行重复同一电位、参比、窗口、绝对电量及来源，只计一次电荷。用下列片段替代手填的 `faradaic`，按 ID 逐次读取同一 SHA256，不按行号或电位排序配对。独立净量模式另增 `net_amount_mol` 列（所列产物逐行填写有符号 mol），把 `amount_basis` 换为 `net_amounts_mol`；此时流量指标仍只使用进出口列。

```json
{"faradaic":{"charge_from":"flow_table","amount_basis":"window_mean_flow",
 "amount_source":"synthetic interval mean","electron_equivalents":{"CH4":8,"C2H4":12},
 "electron_source":"overall CO2 reduction half-reactions"}}
```

回看 `flow_table` 的电位、标度和记录号，以及 `faradaic.source` 中的电荷与时窗。少列一种产物不改变其他产物的 FE；不同电荷下按 FE 与按产物内份额比较可能顺序相反。不要把未报产物填零。

`listed_carbon_per_inlet_reference.values` 按物种保留带符号比值；负数为净消耗，不作正收率。`carbon_cofeeds` 列出可能的其他碳源。若按入口反应物碳定义碳收率，用所求产物的净增碳流量除以入口反应物碳流量；两项均有定义时也等于转化率乘 `listed_carbon_per_consumed_reference.values` 对应项，本例 CH₄ 为 12%。不要乘以所列产物内份额。

前两行按定义合计 100%，不证明碳闭合。第三行只解释了 32/40，尚差 8 mmol C/min。核查漏测副产物、积碳、其他物流和测量误差，不将差额指定给某个物种。共进料 CH₄ 也可能参与反应，不能凭净差确定碳来源。列入的产物若净消耗，单列带符号的差值，不取绝对值或静默剔除；分母为零或未分辨时不报比例。

### Cantera 已有温度扫描结果 · 不同进料下的净生成速率图与竞争产物选择性（甲烷生成 CO 和 CO2 的份额与转化率边界）

若输入是反应器进出口流量而非求解回执，改用上面的[流量与分母](#flow-basis)。

只读查询，不需要重新加载机理或运行 Cantera。把原 `cantera_surface` 结果的 **完整** `required_followups[0]` 作为下例的 `prediction` 对象，保留 `temperature_comparison`、单位、机理与来源。先用同一工具的 `handoff: {"cantera_schema":"rate_plot"}` 查字段。

**Fragment:** 复用已有温度点，不拟合活化能。用原预测对象替换空对象。默认画速率；在 cantera_rate_plot 中加 metric="selectivity" 看甲烷生成 CO 和 CO2 等竞争产物的摩尔份额。species 只筛显示物种，不改变原分母；不能用净界面速率代替转化率。

```json mcp=chem_compute_campaign_plan_followups case=cantera-rate-plot
{"task":{"task_family":"microkinetics","task_id":"rate-figure","gate_status":"PASS",
  "handoff":{"cantera_rate_plot":{"prediction":{},"species":["CO","CO2"]}}}}
```

读取 `required_followups[0]` 的 `status` 和 `document`。独立恒温点按散点呈现，负值为净消耗。失败点、低于或等于分辨率的通量及未达到所请求稳态容差的点留空，不补零；瞬态仍可按同一时刻比较。图稿的 `datasets[].source.point_sources` 保留原始值、分辨率、稳态检查或失败原因，`analysis_input_identity.isotherms` 保留机理摘要和进料。结果是调用者提供的预测，不是重新鉴定的实验数据。

比较不同温度的产物分配时，核对 `analysis_input_identity.isotherms` 中的机理摘要、进料、初始覆盖度和 `endpoint_kind`。瞬态用同一 `transient_horizon_s`；稳态计算时该时间只是稳态求解前的积分时长。回看会核对参考历史末时刻和各成功温度点的记录。旧结果的 `horizon_evidence=reference_history_only` 表示只能复核参考点，不能把不同批次的行拼成同一时刻。时间不一致时请恢复完整原始结果，分别比较。即使时间相同，净生成份额的变化也不能单独证明某个基元分支起主导作用，更不等于匹配转化率。

同温同时间、不同进料的产品分布应分批回看，不把多批结果拼成同一进料。例：原 `selectivity_products` 为 CO、CO2，回看时设 `"metric":"net_rate","species":["CH4","CO","CO2","AR"]`，不用把反应物或惰性气体加入选择性分母。`point_sources` 的 `feed_mole_fraction` 是进料摩尔分数；`raw_rate` 是单位面积的瞬时净生成速率，不是累计生成量。入口已有 CO 也可能净生成或净消耗。若 CO 净消耗，不把它当作正产物或把 CO₂ 全归因于甲烷。零值和分辨率以下的值查原始记录，不当成已确证的零反应。

要判断差异是否来自进料，先对照图题的 Surface 短码与表中 `surface_source_sha256`。该摘要包括机理路径和文件摘要、Cantera 版本、气相/表面相及初始覆盖度，不含进料。短码不同先核实变更，不直接归因于进料；文件修订也可能只是注释变化。新结果逐个成功温度点核对摘要。旧结果 `surface_evidence=prediction_only` 只有整次预测的来源声明，可分别回看，不足以验证每个温度点的来源。不同批次不要拼接；相同摘要也仍须核对压力、观察时刻、分母和所改进料。

新扫描的 `conditions[].feed` 记录压力、非零进料摩尔分数，以及产物列表以外进料物种的净速率和分辨率。旧结果 `feed_evidence=reference_only` 仅有公共进料声明，未列入原产物列表的进料速率可从参考温度的 `rates` 回读，其他未存温度点以 `feed_rate_not_recorded` 标记。不同进料各自作图，对照相同温度、时间和物种口径。

要画原来记录的选择性，在 `cantera_rate_plot` 内设 `"metric":"selectivity"`。先核对返回的 `denominator_species` 与问题指定的产物全集。分母为这些气体的界面净生成速率之和，`point_sources` 保留分母、单项速率和全相元素平衡误差。只显示 CO 时仍用原分母。若只记录一个产物、原份额不可用或该物种通量未分辨，保留缺口，不把唯一记录当成 100% 选择性。

**碳基份额**：若指定产物碳数不同，在同一 `cantera_rate_plot` 内改用 `"metric":"carbon_share"`。用机理气相组成记录的 `product_carbon_atoms` 给净速率和分辨率加权，份额为 `nC_i × r_i / Σ(nC_j × r_j)`；分母包括原列表全部含碳产物，至少两种。`species` 只筛选要显示的含碳物种。例：CH₄、C₂H₄ 等摩尔净生成时，原 `selectivity` 均为 1/2，碳份额分别为 1/3 和 2/3。CSV 的 `listed_carbon_rate_sum` 用 `kmol_C_m^-2_s^-1`，`raw_rate` 仍是分子净速率。这不是进料转化率或碳收率。旧回执若缺机理碳数或逐点来源，仍可回看摩尔份额；需用核对过摘要的原机理补做记录，不按名称猜碳数或手填缺项。

先查 `denominator_species`。若原列表只含 CO₂ 和无可分辨净生成的 C₂H₄，CO₂ 在该列表内可以是 100%，并不排除列表外还有 CO。非含碳气体不进分母。某个列入的含碳物种净消耗时，即使合计为正也不报份额；图稿和 CSV 的 `consumed_carbon_products` 标明净消耗物种，包括被显示筛选隐藏的物种。未分辨点保留 `raw_rate`，不把空白 `carbon_share` 写成零。这些份额不检验完整碳平衡。

例如，只有 CO、CO₂ 两种指定产物时，CO 摩尔份额为 `r_CO/(r_CO+r_CO2)`，两者均为可分辨的正净生成时才比较 `r_CO/r_CO2`。二者各含一个碳，故此例两者之间的碳份额与摩尔份额相同；多碳产物不等价。先核对同一底物、其他含碳来源和遗漏产物。全相守恒不代表瞬态无表面积累。固定气体储库没有反应器进出口流量，不能由此推出甲烷转化率、收率或实验选择性。

若状态为 `ok` 或 `partial`，按[可视化 Skill](../../chem-scientific-visualization/SKILL.md)将 `document` 交给 `visualization_scientific_plot` 的 `save`，以相同的项目和图稿路径 `load` 回读，再 `export` 为 SVG。核对 `figure_identity` 和文件摘要；需保留图稿 JSON 才能回查未绘制的数据。`unavailable` 表示没有可绘制点，先检查数据来源与缺失原因。

导出核对表：用同一个 `visualization_scientific_plot`、`project_root` 和已保存的图稿 `path`，设 `operation:"export", format:"csv", output_stem:"products"`（不同时传 `formats`）。比较温度前先对齐 `endpoint_kind`、`observation_time_s`、`feed_mole_fractions`、压力、初始覆盖度和 `denominator_species`。稳态求解没有瞬态观察时间，不把 `transient_horizon_s` 当作达到稳态所用的时间。表中 `raw_rate`、`listed_net_rate_sum` 使用 `rate_units`；`plotted_value` 使用 `plotted_unit`，缺口留空而不是零。图题中的进料为简写，精确值看 CSV。

### Cantera mapped networks and native comparisons

To cross-check your own open network, use `{"cantera_schema":"mapped"}` and pass it as `cantera_mapped.network`. Supply the reference site density in mol cm⁻² with its source, and partial and standard pressures in bar for every ideal-gas reservoir. The mapping supports neutral monodentate species and multiple conserved site pools, including spillover that preserves each pool inventory. It represents the pools in one ideal Cantera surface phase. The native phase density is the reference site density multiplied by the sum of pool capacities. Returned `coverage` is amount per reference site and each sample reports `pool_balance_error_per_reference_site`. The mapped equilibrium constants use the supplied free energies at the chosen temperature. Supply complete energy inputs for each new temperature. The endpoint derivative tests stationarity at the specified time. Use the internal MKM model for CHE, liquid activities, lateral interactions, coverage-dependent barriers and film transport. Correct the site mapping or use that model for multidentate species. [Cantera 3.1 surface thermodynamics](https://www.cantera.org/3.1/python/thermo.html)

For surface mechanisms, compare the coverage derivative and its numerical resolution with the requested steady tolerance. Check `steady.residual_resolution_s_inv` even after a steady solve. The estimate uses spacing at the sum of the creation and destruction rates scaled by the number of reactions, in the same units as the residual. A smaller target remains unresolved. Keep the final transient history sample distinct from the optional steady solve.

The [Cantera 3.1 diamond CVD example](https://cantera.org/3.1/examples/python/kinetics/diamond_cvd.html) identifies carbon transfer into the adjoining solid phase. This fixed-reservoir transient uses synthetic conditions. Read `rates.bulk_species_net_production.diamond["C(d)"]` in kmol m⁻² s⁻¹ and `rates.element_balance_error` across all phases. Omitting solid carbon leaves an apparent carbon deficit. Positive deposition at a transient endpoint does not establish steady growth.

Check `gas_flux_resolution_per_site_s` on mapped networks or `rates.gas_flux_resolution` in native interface units. They use the larger of the rounding floor and the requested residual tolerance, converted by site density for a native interface. Below the combined product threshold, the signed fluxes remain available and selectivity is withheld. Steady log-rate control also requires positive resolved production in the baseline and both perturbations. Increase the observation horizon and check the residual, rate scale and numerical precision before tightening the tolerance. If `cantera_gas_pressure_out_of_range` appears, check the pressure units. The native gas state must reproduce the supplied total pressure to relative tolerance 1e−10.

```json mcp=chem_compute_campaign_plan_followups case=cantera-diamond-flux
{"task":{"task_id":"diamond-carbon","task_family":"microkinetics","gate_status":"PASS",
  "handoff":{"cantera_surface":{"mechanism":"diamond.yaml","surface_phase":"diamond_100",
    "temperature_k":1200,"pressure_pa":2666.447,"expected_site_density_mol_cm2":3e-9,
    "gas_mole_fractions":{"H":0.002,"H2":0.988,"CH3":0.001,"CH4":0.009},
    "surface_coverages":{"c6HH":1.0},"sample_times_s":[0,1e-7,1e-5],"time_s":0.001}}}}
```

```json mcp=chem_compute_campaign_plan_followups case=cantera-mapped-open
{"task":{"task_id":"cantera-mapped-fixture","task_family":"microkinetics","gate_status":"PASS",
  "handoff":{"cantera_mapped":{"site_density_mol_cm2":2e-9,
    "site_density_ref":"synthetic site density","source":"synthetic reversible comparison",
    "sensitivity":{"transition_state":"ads","shift_ev":0.0001}}}}}
```

In the mapped example, the optional `sensitivity` reports finite-time coverage and net flux derivatives per eV for a paired change to the named transition-state energy. It moves both barriers consistently. Repeat with a smaller step before interpreting the derivative in a new network. If the perturbed barrier is invalid, use a smaller step or revise the sourced model.

### Cantera 反应分流对照 · 稳定中间体与降低势垒对产物分支比例、选择性的影响

有已审核的 `kinetic_task` 且 `handoff.cantera_compare.conditions` 已含各组输入，直接按 `{"task": kinetic_task}` 调用本工具，勿改模型、覆盖用户选择或再套示例。若需查格式，在同一已审核任务的副本中只把 handoff 换成下面的格式查询。不要用任务顶层 `schema=cantera_compare`，也不要替缺审核的任务填 PASS。

若只有一份开放网络与各组能量，以同一 `input` 分别构造基准和各假设的 `{id,input}`。核实温度、方法、标准态、初始覆盖度、气体分压与标准压、位点密度、时刻与 `selectivity_products` 分母相同；`network` 用该组 `species.*.g_ev` 和每步 `forward_barrier_ev`，注明 `source`。若给的是同参照的绝对 TS 能量，正向势垒为 TS 减去反应物自由能的计量和；逆向以产物为基准。仅稳定中间体且绝对 TS 不变时，必须同步更新以它为反应物的正向势垒；仅降低某个 TS 时两侧势垒同降，物种能不动。不要把改前因子或只改正向势垒称为中间体稳定化。缺 TS 或其变化约定时先补证据。

读 `required_followups[0].conditions` 的各组 `status`、`steady`、`endpoint.coverage`、`endpoint.reservoir_production_per_site_s`、`endpoint.selectivity` 和 `comparison`。明确哪种读数可区分假设，未达稳态只比同刻；没有实测约束不选真机理。只修改势垒的 `barrier_variant` 不适合改变物种能。

Use the gated `{"cantera_schema":"compare"}` query to inspect the multi-condition input. Supply each condition with its own complete temperature, gas partial and standard pressures, and source. Compare coverage and signed production over the sampled history, site balance at each sample, and the standard-state log ratio of forward to reverse rates. `detail="summary"` keeps endpoints and comparison metrics. Resubmit individual failed conditions with corrected inputs. Positive resolved product fluxes support the optional selectivity derivative at the endpoint. That derivative describes the specified finite-time state. A steady-state control analysis requires stationary baseline and perturbed trajectories.

```json mcp=chem_compute_campaign_plan_followups case=cantera-compare-conditions
{"task":{"task_id":"compare-schema","task_family":"microkinetics","gate_status":"PASS","handoff":{"cantera_schema":"compare"}}}
```

For a run, replace the schema query in `handoff` with `cantera_compare` containing named `conditions` with `id` and `input` in the mapped-network schema.

### Cantera mapped single-path transient · 单路径瞬态验证

For an executable comparison, use the synthetic two-step pathway below. Both reservoirs have the same composition and distinct labels. A has activity 1.5 and B has zero partial pressure. The site balance gives dθ/dt = 1.5 k₁(1−θ) − (k₁ + k₂)θ. Compare the full time series, signed fluxes and coverage derivative against this equation. Positive `B` means net production.

```json mcp=chem_compute_campaign_plan_followups case=cantera-pathway
{"task":{"task_id":"two-step","task_family":"microkinetics","gate_status":"PASS",
  "handoff":{"cantera_mapped":{
    "site_density_mol_cm2":2e-9,"site_density_ref":"synthetic","source":"two-step analytic",
    "selectivity_products":["B"],"sensitivity":{"transition_state":"ads","shift_ev":0.0001},
    "network":{"model":"open","pools":{"M":1},"initial":{"*":1,"X":0},
      "time_s":50,"sample_times_s":[0,0.1,0.5,25],"residual_tolerance_s_inv":1e-8,
      "species":{
        "*":{"formula":"","charge":0,"sites":{"M":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
        "X":{"formula":"CO","charge":0,"sites":{"M":1},"g_ev":0,"evidence":"analytic","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
        "A":{"formula":"CO","charge":0,"sites":{},"g_ev":0,"evidence":"analytic","pressure_bar":0.75,"standard_pressure_bar":0.5,"unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
        "B":{"formula":"CO","charge":0,"sites":{},"g_ev":0,"evidence":"analytic","pressure_bar":0,"standard_pressure_bar":2,"unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"}},
      "steps":[
        {"ts":"ads","reactants":{"A":1,"*":1},"products":{"X":1},"forward_barrier_ev":0.76,"imaginary_modes":1,"connectivity_evidence":"synthetic A to X","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"},
        {"ts":"release","reactants":{"X":1},"products":{"B":1,"*":1},"forward_barrier_ev":0.79,"imaginary_modes":1,"connectivity_evidence":"synthetic X to B","unit":"eV","temperature_k":300,"method_profile":"test","reference_state":"gas"}
      ]}}}}}
```

### Reuse one completed open prediction for a Cantera check

In a `bridge_batch`, name the open-network item `internal`. Use this child
in the same `items` array, or append it through `changes` to the saved batch.
Set `detail_ids:["native"]`. The child does not need a second network.
For the `cantera-pathway` example, put its `network` alone in the parent's
`handoff` and keep the same site-density evidence and product list here:

```json
{"task_id":"native","task_family":"microkinetics","gate_status":"PASS",
 "depends_on":["internal"],"cantera_from_task":{"task_id":"internal"},
 "handoff":{"cantera_mapped":{"site_density_mol_cm2":2e-9,
   "site_density_ref":"synthetic","source":"two-step analytic","selectivity_products":["B"]}}}
```

Use the same `system_ref` on both items when supplied. A successful
`details.native.required_followups[0]` reports `parent_comparison` against
the **original** trajectory, in addition to the adapter's own SciPy rerun.
Differences are Cantera minus parent. Compare the history maxima, signed
endpoint differences and resolved net molar fractions. A missing selectivity
difference means no common resolved split, not perfect agreement. If the
parent's steady review already reports the desired selectivity, omit
`selectivity_products` to reuse that list.

For a saved neutral temperature/pressure sweep, change the binding to
`"cantera_from_task":{"task_id":"grid","condition_index":2}` and list
`grid` as the dependency. Use the global index in a successful recorded
row, not the page-relative position. The child takes that point's species
energies and barriers, not the reference temperature's values. Compact
pages require the matching original open-network grid. For a reservoir
case on an already declared ideal gas, the control sets `p = a × p°`;
for example, `a = 0.25` with a supplied `p° = 0.5 bar` gives 12,500 Pa.
Check the control evidence and `pressure_basis` in `parent_comparison`.
If you selected a saved `barrier_from_task` child, use its ID as both
dependency and `cantera_from_task.task_id`. Check `control_source` or
`barrier_hypothesis` in `parent_comparison`. This compares the resolved
baseline or hypothetical condition. No second solve of the original
grid is needed.

To cross-check local control, explicitly request Cantera `sensitivity`
on a reviewed TS using the same `shift_ev` as `steady_review.step_ev`
and list the desired products. This triggers paired native solves. Inspect
`parent_comparison.steady_control_comparison`: differences are dimensionless
Cantera minus parent. Both must support stationary control, but the native
terminal-pair and parent multiple-start criteria differ. A finite-time
derivative alone is insufficient. Selectivity-control differences also
require identical product sets.
With only summary evidence, `comparison_scope=recorded_endpoint`:
the new adapter's time series does not turn the old endpoint into an
observed history. Use `detail="full"` with `limit=1` at that index to
retain a sampled history when the parent has time samples.

The selected model must have one resolved neutral condition, explicit partial **and**
standard gas pressures and the mapping assumptions above. Activity alone
does not identify a pressure. Do not convert a CHE network by dropping
charge, potential or pH. A dependent check is a numerical cross-check,
not evidence of a different physical mechanism or independent energy inputs.

For two competing exits, add gas C like B but with a 1.25 bar standard
pressure and a second X → C + * release with a 0.81 eV barrier and its own
transition-state label and evidence. Request products B and C. With both
product pressures zero at 300 K, X approaches 0.507116 per reference site
and the B fraction is 0.684307. A's pressure is 0.75 bar, its activity 1.5,
and the native gas pressure 75,000 Pa.

For a scale check, omit sensitivity and set both `pools.M` and `initial.*` to 1e-14.
Run the network directly and through `cantera_mapped`. At 0.5 s expect `coverage.X / pools.M`
near 0.414457624 with the two normalized coverages summing to one. The internal
`solver_tolerances.policy=site_capacity_v1` scales the absolute error tolerance with available
capacity, following [SciPy's component tolerance convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
For the steady check, both solvers divide each absolute derivative and numerical floor by the
smaller of one and the limiting site capacity per adsorbate. The internal solver also applies this
rule to film capacity per unit activity. The maximum gives the conservative `residual_s_inv`
and its numerical floor. The raw maxima remain in `surface_residual_per_site_s` and, for films,
`film_residual_per_site_s`. At 0.5 s expect about 0.357 s⁻¹ and an unresolved steady check, even
though the raw surface change is only 3.57e-15 per reference site per second. Recheck old
small-pool predictions from the original inputs. If the absolute tolerance underflows, revise
the reference-site unit consistently for amounts, activities, kinetic orders and rate constants.

For comparison put the complete `cantera_mapped` value in each `conditions[].input`. The list and distinct IDs must be valid. A failed physical input retains its ID and reason. Correct that point and retry it separately. Follow the [Cantera 3.1 interface rate units](https://cantera.org/3.1/python/kinetics.html). Use an integer count of one imaginary mode backed by connectivity evidence.

The same lower bound applies to static MD-conditioned `sensitivity_ev` entries. For the two-marker CO and NH₃ example try `"sensitivity_ev":{"tsC":1e-30,"tsN":0.0001}`. The first entry should be unresolved, while the second retains signed derivative estimates. Retry `tsC` at 0.0001 eV. Keep the original mean activity fixed and check that the two product selectivity derivatives sum to zero.

For paired rate control, raise `shift_ev` (or internal `steady_review.step_ev`) if `barrier_step_below_numerical_resolution` is returned. The baseline is retained. Both perturbed saddles must differ from the initial energy and the Eyring log-rate shift must exceed the trajectory solver's relative tolerance. This is a lower bound for attempting the derivative. Check convergence with multiple shifts and time horizons before interpreting it. See [SciPy's finite difference accuracy notes](https://docs.scipy.org/doc/scipy/reference/generated/scipy.differentiate.derivative.html).

With at least two samples in the final stationary window of each baseline and perturbed run, `steady_control` may report dimensionless derivatives of log net rate and log selectivity. It estimates `-kBT × d ln(observable)/dG‡` while holding species energies and reservoirs fixed. The diagnostic withholds coefficients for unresolved steady residuals or nonpositive product fluxes. Consider longer windows and smaller energy perturbations when assessing a new system.

For mapped sensitivity, inspect `steady_control.max_product_flux_drift_per_site_s`. The `cantera_terminal_pair_residual_and_product_flux.v1` criterion compares the last two samples in the baseline and both perturbations. Each surface residual and its rounding floor must meet the network tolerance. Each listed product's flux drift must meet `sensitivity.flux_drift_tolerance_per_site_s`, which defaults to the numerical value of `network.residual_tolerance_s_inv` on a per-reference-site basis. Choose an independent flux tolerance where the observable warrants it. If `product_flux_drift_exceeds_tolerance` appears, extend the horizon and choose well-separated late samples. A slowly releasing spectator can leave small coverage derivatives while production is still changing. The finite-time derivative remains available. Check longer windows and other initial populations before inferring a unique steady state.

For a data-only CatMAP handoff, discover `{"catmap_schema":"export"}` or `{"catmap_schema":"readback"}`. The export records ordered descriptors, species, conditions and reversible barriers at the declared reference descriptor in a Chem Compute JSON receipt. Use the payload and its SHA-256 together for `catmap_readback`. You can attach a `result` with the CatMAP version, source SHA-256 and coverage points indexed by the exact exported descriptor values. Read back the missing point count and retain any original solver diagnostics. A native CatMAP setup needs separately reviewed species definitions, energy scaling and a descriptor model that reproduces the supplied conditions. This JSON format has no executable setup code and cannot express potential-dependent energetics. [CatMAP model setup](https://catmap.readthedocs.io/en/latest/tutorials/creating_a_microkinetic_model.html)

For cross-checking CatMAP at the barrier reference descriptor, supply `catmap_readback.comparison` with the matched open `network` and `flux_tolerance_per_site_s`. Bind explicit gas partial pressures to the export and use a matching 1 bar standard for every gas. Specify identical elementary-step IDs, directions, and two barriers. A single unreported surface species can be recovered by the unit site inventory. Include signed `net_gas_flux_per_site_s` for each gas when comparing rates. The comparison checks stationarity of the supplied coverage and the sampled terminal window of the internal trajectory. When either is unresolved, retain the external coverage receipt and revisit the solver residual, model or observation horizon.

For an open, non-equilibrium CatMAP replay, provide signed `net_gas_flux_per_site_s` for every declared gas species and optionally set `selectivity_products` in the export to the declared product gases. The readback reports `non_equilibrium.status="reservoir_driven"` when any flux exceeds the fixed numerical threshold, plus positive and negative flux counts. It returns one selectivity row per evaluated descriptor. A consumed product or denominator below `1e-14 per_reference_site_s` withholds the fraction. A zero-flux or equilibrium point is reported as `net_flux_unresolved`, so it does not support a finite catalytic turnover claim. The native Cantera surface route applies the same distinction to its fixed gas reservoirs and returns the selected product fluxes in `gas_net_interface_fluxes`. Preserve the K, Pa, bar, site-density and reference-state fields from the source receipt when comparing engines.

Use CatMAP's signed `turnover_frequency_map` for replay. Its `production_rate_map` clips net consumption to zero. The upstream CO oxidation regression at 500 K runs with CO₂ partial pressure zero and checks both reactant-to-product flux ratios. The source MCP readback compares the reference coverage and gas turnover with the internal solver using the same directional constants and 1 bar standard state. When roundoff in gross forward and reverse fluxes dominates the requested tolerance, inspect `external_residual_resolution_s_inv` or choose a condition with resolved net rates. The test uses the reviewed CatMAP source on the test interpreter's Python path and selects `native_catmap_nonequilibrium_co_oxidation_replay`. [CatMAP solver output implementation](https://github.com/SUNCAT-Center/catmap/blob/ed04f9146a787b0e63b6febd96d8fe3b314c251b/catmap/solvers/solver_base.py)

To reproduce the external run and round trip with CatMAP 0.3.1 at `ed04f914`, run `chem-compute-test packages/chem_compute_core/tests/test_campaign_handoffs.py -k native_catmap_dissociative_adsorption_replay` from a source checkout with the reviewed CatMAP source on the test interpreter's Python path. The test authors a fixed H₂ dissociation mechanism with frozen free energies, four temperature/pressure coordinates and a known equilibrium. It reads `coverage_map` and signed `turnover_frequency_map` from the external engine, then compares each reference condition through source MCP. This equilibrium example tests zero net flux and site occupancy. It does not qualify finite catalytic turnover or electrochemical kinetics. [CatMAP source revision](https://github.com/SUNCAT-Center/catmap/tree/ed04f9146a787b0e63b6febd96d8fe3b314c251b)

For `selectivity_products`, explicitly include every selected gas in `gas_partial_pressures_bar`, including zero-pressure products. An omitted coverage can be a vacancy. The comparison returns its reconstructed value in `inferred_coverage`. The signed flux must match both the internally integrated endpoint and the mass-action rates at the supplied coverage. Inspect `net_gas_flux_external_minus_at_supplied_coverage_per_site_s` on disagreement. A small surface residual alone can hide a different stationary branch or inactive population.

When a requested comparison fails at the reference point, the replay retains its raw fluxes in `result.points`. The flow summary omits `excluded_descriptor` from the counts and marks its selectivity `comparison_unresolved`. Other descriptors remain caller-supplied observations. For a matched reference, `flux_discrepancy_floor_per_site_s` takes the larger of the two flux discrepancies and the two numerical resolutions per gas. The selected total must exceed the sum of those floors and 10⁻¹⁴ per reference site per second. Otherwise `unresolved_denominator` withholds the fractions. A lone unresolved trace product cannot establish full selectivity.

For a temperature sweep with frozen thermochemistry, repeat the reference point in a fresh CatMAP model at each temperature. The [CatMAP 0.3.1 rate cache](https://github.com/SUNCAT-Center/catmap/blob/ed04f9146a787b0e63b6febd96d8fe3b314c251b/catmap/solvers/steady_state_solver.py#L64-L78) can reuse a rate across temperatures when all energies are unchanged. For H₂ + 2* ⇌ 2H*, check θ/(1−θ) = √(p/p°) exp[−ΔG°/(2kBT)] using the same standard state and the [solver's Boltzmann constant](https://github.com/SUNCAT-Center/catmap/blob/ed04f9146a787b0e63b6febd96d8fe3b314c251b/catmap/model.py#L180). A discrepancy below the coverage display precision can still violate the kinetic residual tolerance. Report that comparison as unresolved.

For an analytic replay, start with the `cantera-pathway` network above. Set A to 1.5 bar, B to 0 bar and both gas standards to 1 bar. Export both steps with equal forward and reverse barriers, a single descriptor at the reference point and `coverage_species=["X"]`. Read back θ = 1.5 k₁/(2.5 k₁+k₂) and signed A,B fluxes −k₂θ,+k₂θ with the source digest and `flux_tolerance_per_site_s=1e-7`. If an inert species occupies half the sites, halve θ and both fluxes and put that population in the initial state. Reusing the original fluxes should give `unresolved_or_disagrees`. For reactions with multiple copies of the same gas, verify stoichiometric factors from individual rates before replay. The [CatMAP 0.3.1 turnover function](https://github.com/SUNCAT-Center/catmap/blob/ed04f9146a787b0e63b6febd96d8fe3b314c251b/catmap/solvers/mean_field_solver.py) assigns a single signed contribution per gas in each reaction.

### Frozen hydrogen dissociation

Use the `kinetics-backend-probe` example to check `backends.catmap.condition_limits` and `recovery.native_rate_mismatch`. A neutral reference comparison cannot validate a voltage or pH descriptor. Such observations remain available with `comparison.status=unsupported_network`. For proton or electron exchange, use the open network with `che` and a documented reference potential. The `spatial_che_protocol` example also applies these shifts to individual lattice events.

Start with `h2-pair-thermodynamics` in [the electrochemistry Skill](../../chem-electrocatalysis/SKILL.md). Verify the two-site reaction energy of −0.030 eV. The independent synthetic saddle gives 0.76 eV forward and 0.79 eV reverse. Query `catmap_schema` for `export` and `readback` first. The following call prepares a data-only comparison at 300 K and log₁₀(p/bar) = −0.2.

```json mcp=chem_compute_campaign_plan_followups case=catmap-frozen-h2
{"task":{"task_id":"H2-300K","task_family":"microkinetics","gate_status":"PASS",
 "handoff":{"catmap_export":{
  "model_profile":"H2-dissociation","temperature_k":300,
  "pressure_bar":0.6309573444801932,"gas_partial_pressures_bar":{"H2_g":0.6309573444801932},
  "site_density_mol_cm2":2e-9,"descriptor_names":["temperature","logPressure"],
  "descriptor_values":[[300,-0.2]],"barrier_reference_descriptor":[300,-0.2],
  "species_names":["H2_g","s","H_s"],"coverage_species":["H_s"],
  "steps":[{"id":"dissociation","reactants":{"s":2,"H2_g":1},"products":{"H_s":2},
            "forward_barrier_ev":0.76,"reverse_barrier_ev":0.79,"evidence":"synthetic H-H saddle"}],
  "rate_reference":{"convention":"catmap_0.3.1_eyring","method_profile":"frozen_fixture","reference_state":"1 bar"},
  "source":"frozen H2 test, one fresh model per temperature"}}}}
```

The digest binds the rate convention. Omit `rate_reference` to retain the default SI comparison. The opt-in convention requires CatMAP 0.3.1 with its default kBT/h prefactor, a single temperature per export and an independent model per temperature. It uses kB = 8.617332478×10⁻⁵ eV/K and h = 4.135667516×10⁻¹⁵ eV s from the source linked above. Keep the original energies, standard pressures and tolerances. Do not use this convention with fitted prefactors or other solver releases.

Use `coverage_map`, signed `turnover_frequency_map` and `rate_constant_map` at the **same descriptor**. In `catmap_readback.result.points[]` provide `native_rates_s_inv` indexed by exported step ID. Map the forward block and then the reverse block in the solver's elementary reaction order. The 300 K example gives approximately `{"dissociation":{"forward":1.0678475513833887,"reverse":0.33460420289570525}}`. Use the actual solver values and source hash. Set `result.source_version` to the observed version and include the exported payload and digest unchanged. Supply the matching open network as `comparison.network`, with independent 1 bar gas standard, `residual_tolerance_s_inv=1e-8`, final samples at 45 and 50 s, and `comparison.flux_tolerance_per_site_s=1e-7`.

Match adsorbate labels to `model.adsorbate_names`. With the numbers solver, this example returns both H occupancy and vacant fraction. Check that they sum to one. Send H occupancy in `coverage` and compare `comparison.inferred_coverage.s` to the native vacant fraction.

Check `comparison.status`, `flow_status` and both `external_residual_s_inv` and `si_external_residual_s_inv`. The native check reconstructs rates from both barriers, checks the submitted constants at relative tolerance 10⁻⁹, then integrates the reconstructed rates. Expect θ(H) ≈ 0.586610 at 300 K and 0.573763 at 330 K. The same coverage evaluated with SI constants can exceed the residual threshold. Keep that discrepancy visible. On `native_rate_mismatch`, check the step order, direction, temperature cache and rate prefactors. Recover missing rate records from the same source before retrying. The `source_sha256` of externally supplied data is a provenance declaration.

Each export binds one barrier reference. With `rate_reference`, other grid points remain raw observations in `result.points`. See `non_reference_replay_only` under `readback.non_equilibrium`. To assess their flux and selectivity, repeat the export and comparison at each point with matching partial pressures and barriers. The test `packages/chem_compute_core/tests/test_catmap_reference_rates.py::test_native_catmap_nonzero_binding` uses two fresh models and compares four points through the source MCP.

For a finite lattice check use a periodic three-site ring, initially empty, with one dissociation assignment per undirected edge. Only zero or two occupied sites are accessible. With a = k⁺p/p° and b = k⁻, the equilibrium mean fraction is 2a/(3a+b). Use this finite-state result for the kMC comparison. The unconstrained mean-field coverage above applies to a different population.

```json mcp=chem_compute_campaign_plan_followups case=catmap-data-export
{"task":{"task_id":"catmap-data-only","task_family":"microkinetics","gate_status":"PASS",
  "handoff":{"catmap_export":{"model_profile":"synthetic","temperature_k":500.0,
    "pressure_bar":1.0,"site_density_mol_cm2":2e-9,"descriptor_names":["binding_ev"],
    "descriptor_values":[[-0.2],[0.1]],"barrier_reference_descriptor":[-0.2],
    "species_names":["*","A*"],"coverage_species":["A*"],
    "steps":[{"id":"exchange","reactants":{"*":1},"products":{"A*":1},
      "forward_barrier_ev":0.6,"reverse_barrier_ev":0.7,"evidence":"synthetic"}],
    "source":"data contract example"}}}}
```

For molecular reaction receipts, confirm that `imaginary_cm1` contains a single strictly negative frequency for each saddle and is empty for every participating minimum. If `frequencies_cm1` and `imaginary_modes` are present, verify their count, signs and zero-based `mode_index` against that same record. Molecular mode indices start at zero, whereas periodic OUTCAR mode indices start at one. On a mode mismatch, check the analysis segment and re-export the full matching conformer and IRC endpoints. Use numerical initial fractions and elapsed seconds, with integer segment indices. For a compact receipt the consumer can check only the fields supplied.

Read the operation-specific `caveats` alongside `required_followups`. A schema request
describes inputs only. A CatMAP export prepares data, and readback checks supplied
results against the source and conditions. For Cantera surface transients check
the fixed gas reservoirs and endpoint residuals. For mapped open networks verify
balances and rates. Examine failed conditions separately in a comparison.
The closed transient warning applies to `closed_single_site_transient`.

<a id="closed-flux"></a>

### 单步净生成转负但累计量增加？封闭网络产物何时开始净消耗：单步净通量、物种总通量与覆盖度差

先确认目标物种、时间窗及边界。单步变号可能被其他生成步抵消；即使物种总通量已转负，前段累积也可能更多。若所谓“总量”指同一时刻的物种库存仍在增加，封闭模型中应核对所有支路的合计和符号，而非用有限时间窗差值代替瞬时导数。若指固定进料的 Cantera 表面，改查 `cantera-history-window` 的界面面积累计量；出口产率另需同窗进出口物料与基准。

在项目 Python 环境中，从仓库根目录读取获准的旧 JSON。可用下节请求返回的成功结果（或其外层 `response`），也可直接给单条 `closed_single_site_transient`。必须有 `history`；只有末点不能定位变号。末尾参数为目标物种 ID，不是 TS 名。

```sh
python -B .codex/skills/chem-reaction-kinetics/scripts/closed_flux.py run.json B
```

只读，不再传播。按 `rates` 方向以正向减逆向核对历史通量；目标在产物侧加、反应物侧减，合计所有相关步骤。读 `sign_change_brackets` 中首个 `to_consumption` 的 `left/right`（x 秒，y 每位点净生成速率 s⁻¹）。这是采样能夹住的区间，不是第一次切换的精确时刻、寿命或产率。首点已为负则可能更早就在消耗。单点、仅到零或没有变号不能排除区间内漏变。恰为零的点列在 `sampled_zero_s`；`roundoff_unresolved_s` 只标出相消后不超过正逆绝对通量和 16 个浮点间距的非零值，不是实验检出限。两类点都保留，不独自判反转。

问“这段时间累计多了多少 B，单步变号后总体也减少吗？”时，在命令末尾追加 `--window-s 0.3 0.4`（替换成 `history` 中确实存在的两个秒数）。读 `inventory_window.net_change_per_site`：封闭单池的末减初覆盖度，即每位点的净增加量，不是总生成、出口量或瞬时速率。对照 `start/end` 的 `coverage`、所有相关步按目标方向的 `terms[].contribution` 和合计 `net_per_site_s`。一条支路反转不代表物种总通量反转；即使窗末已净消耗，整窗仍可净积累。不要以稀疏点的梯形积分替代库存差，也不能由总差反推各步累计贡献。缺端点时改选实际记录的窗口并说明，不补零。

把输出 `document` 原样交给 `chem_compute_call_tool`（`server="visualization", tool="visualization_scientific_plot"`），以授权 `project_root`、新 `path="net.plot.json"`、`operation="save"` 保存；同路径 `load` 核对，`export` 加 `formats=["svg","png"]` 出图。图轴默认放大首次观测到的转消耗区间，去掉两轴 `bounds` 可看全程。图稿保留全部样点；按 `source.point_sources` 的零基 `history_index`、`terms[].rate_index` 反查原件，复用前核 `source_sha256`。不适用于气相体积源项或固定储库的界面通量。

**Recorded:** 封闭单池产物何时开始净消耗？先运行 `python -B .codex/skills/chem-reaction-kinetics/scripts/closed_flux.py run.json B --window-s 0.3 0.4`，替换为实际回执、目标物种和两个已记录秒数。用 `inventory_window.start/end.terms[].contribution`、`net_per_site_s`、`net_change_per_site` 区分单步、物种合计和累计增减，不是产率。固定进料界面改查 `cantera-history-window`。以下仅重开已保存的散点图；首次先按上文保存输出 `document`，替换项目目录和图稿路径。

```json mcp=visualization_scientific_plot case=closed-flux-window
{"server":"visualization","tool":"visualization_scientific_plot","arguments":{"project_root":"/path/to/project","operation":"load","path":"net.plot.json"}}
```

### Fast closed reactions from a free-energy receipt

Use the following synthetic reversible pair to check very fast interconversion. Request `chem_compute_project_free_energy` first. Insert its entire successful result as `task.handoff.free_energy` in the second request. Keep state identifiers, references, atom counts and endpoint connectivity together. Replay checks source failures, energy units and supplied electronic components. When provided, use consistent nonblank strings for `method_version`, `energy_reference`, `support_id` and `system_ref` throughout this single-site network. If the receipt contradicts its source, rebuild it from the corrected records before solving.

```json mcp=chem_compute_project_free_energy case=fast-isomerization-free-energies
{"temperature_k":300,"method_profile":"test",
 "reference_stoichiometry":{"A":{"H2":-1},"B":{"H2":-1},"TS":{"H2":-1}},
 "states":[
  {"state_id":"A","unit":"eV","method_profile":"test","temperature_k":300,"delta_static_ev":0,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["synthetic A frequency"],"net_formula":"H2","charge":0,"site":"top","reference_state":"gas-1bar","imaginary_modes":0,"trajectory":{"identity":"graph_preserved","retain_original_label":true,"initial":{"bonds":[[0,1]]},"final":{"bonds":[[0,1]]}}},
  {"state_id":"B","unit":"eV","method_profile":"test","temperature_k":300,"delta_static_ev":0.02,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["synthetic B frequency"],"net_formula":"H2","charge":0,"site":"top","reference_state":"gas-1bar","imaginary_modes":0,"trajectory":{"identity":"graph_preserved","retain_original_label":true,"initial":{"bonds":[[0,1]]},"final":{"bonds":[[0,1]]}}},
  {"state_id":"TS","unit":"eV","method_profile":"test","temperature_k":300,"delta_static_ev":0.2,"delta_frequency_ev":0,"delta_reference_ev":0,"evidence":["synthetic TS frequency"],"net_formula":"H2","charge":0,"site":"top","reference_state":"gas-1bar","imaginary_modes":1,"trajectory":{"identity":"graph_preserved","retain_original_label":true,"initial":{"bonds":[[0,1]]},"final":{"bonds":[[0,1]]}}}]}
```

```json mcp=chem_compute_campaign_plan_followups case=fast-isomerization
{"task":{"task_id":"fast-pair","task_family":"microkinetics","gate_status":"PASS","handoff":{"initial":{"A":1,"B":0},"time_s":1,"steps":[{"reactant":"A","product":"B","ts":"TS","verified_endpoints":["A","B"],"connectivity_evidence":"synthetic pair"}]}}}
```

At 300 K the barriers are 0.20 and 0.18 eV. For initial A, the B fraction is k₊(1−exp(−(k₊+k₋)t))/(k₊+k₋), approximately 0.315693407 at 1 s. The closed surface, unimolecular and reversible finite-film reference solvers use a [continuous-time Markov transition matrix](https://pmc.ncbi.nlm.nih.gov/articles/PMC4514821/) with [SciPy expm](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.expm.html). The `column_stochastic_expm.v1` method forms a short-time transition then doubles the time by squaring. It checks and corrects each column's roundoff before the next doubling. Inspect `propagation.max_column_defect_before_normalization` and compare the endpoint residual to `propagation.residual_resolution_s_inv`. Cancellation of large opposing fluxes limits the precision of that residual. On a transition mass failure, review rate signs, energy units, time and allowed species before retrying. This calculation concerns a closed transient and does not establish catalytic turnover.

For a two-state generator, `analytic_reversible_pair.v1` evaluates the expression above with `expm1` to preserve small transient fractions. Larger networks use the column-conserving matrix algorithm. Check the slow channels separately when fast steps have already equilibrated.

### External coverage replay

Validate every CatMAP coverage point, including points outside the selected descriptor. Keep a consistent descriptor dimension and species order, unique coordinates and physically valid populations. On a grid or reference mismatch, rebuild the export and matching readback together. Preserve the original signed turnover frequencies for a driven system.

```json mcp=chem_compute_campaign_plan_followups case=external-kinetics-replay
{
  "task": {
    "task_id": "synthetic-external-coverage", "task_family": "microkinetics", "gate_status": "PASS",
    "handoff": {"observations": [
      {"engine": "cantera", "source": "synthetic replay fixture", "source_version": "example",
       "species_names": ["B", "A"], "temperature_k": 300.0, "reference_state": "gas-1bar",
       "method_profile": "test", "site": "top", "time_s": 1.0,
       "initial": {"A": 1.0, "B": 0.0}, "coverages": [0.2, 0.8]},
      {"engine": "catmap", "source": "synthetic replay fixture", "source_version": "example",
       "species_names": ["B", "A"], "temperature_k": 300.0, "reference_state": "gas-1bar",
       "method_profile": "test", "site": "top", "descriptor": [1.0, 2.0],
       "coverage_map": [[[1.0, 2.0], [0.3, 0.7]]]}
    ]}
  }
}
```

For a mapped MKM network, inspect `rates[].provenance.reservoir_activity_exponents` and the recorded standard-state and reservoir activities. The solver applies the activity powers once, with separate forward and reverse stoichiometries. Use `factor_per_assignment` for the spatial mapping factor. With an MD-conditioned or fitted network, carry the recorded activities through the bridge and verify effective rates against the normalized upstream condition. Use the same numeric end time in seconds for both runs, including sub-picosecond windows. Set a nonzero spatial equilibration time to a recorded MKM sample time. Correct either time in the submitted inputs and retry a blocked comparison.

For three roles specify `motif="open_chain"` with the central site second, or `"triangle"`. Check [per-assignment rates and degeneracy](kmc-three-site-degeneracy.md), spectator contributions and the periodic span. Declare directed edges and use `orientation="along"` or `"against"` for directed chains. Choose `options.rate_update="full"` as a reference for the default `"local"` updates. Inspect `options.detail="replicas"` for residence-time coverage, adjacent probabilities, event counts and production blocks. Treat window stability, dimension sensitivity and uncertainty as separate evidence checks before drawing a scientific conclusion.
