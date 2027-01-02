# Machine learning and interatomic potentials

以下为 ChemExpert-73 的方法与适配示例。仅按任务选用科学检查项。`repo:` 指上游版本的资料位置。工具名、资源示例、默认值和界面均须核对当前实现。执行遵循[本项目技能](../SKILL.md)，不能根据示例发起操作或更改授权。

Use [shared scientific execution](../../chem-real-compute-orchestration/SKILL.md). Discover actual scoring, relaxation, training and evaluation backends at runtime. A model catalog, dataset preview, training manifest or executable probe is not training execution. Keep missing training/fine-tuning/active-learning stages explicit and use a configured mature external backend only within the authorized task.

## MLIP scope and force review

Check the installed weight and its head on the `mlip` server before scoring.
This catalog query needs no structure or inference.

```json mcp=mlip_select_model_weight case=material_state_scope
{
  "execution_site": "local",
  "system_kind": "material",
  "purpose": "surface",
  "elements": ["Fe", "Co", "Ni"],
  "weight_ref": "7net-0-11jul2024"
}
```

Read `state_capabilities` and `recipe.applicability.limitations`. Element coverage
only checks registered species. Check training scope and surface validation
separately. For a required state, supply the actual `charge`, `multiplicity`,
`magnetic_state`, `external_field` or `special_electronic_state`. On a blocked
request choose an adapter and checkpoint that consume the requested condition,
or use a state-resolved reference calculation. Never drop a requested state to
obtain a score. Record unconditioned predictions as geometry evidence only.
Local score and relaxation receipts also report `state_capabilities` for
each selected weight (under `models[]` for a panel). Passing a state to an
adapter does not establish checkpoint accuracy for that state. An unknown
training scope remains unverified even if the forces change with charge.

For `mlip_compare_model_agreement`, preserve the original applicability and
state fields on both frames. Carry each weight’s `state_capabilities` from the
selection or score receipt into the corresponding ML input, without rewriting
the original record. Check the weight, digest and head. A nonzero field or
multiplicity above one needs `external_field` or `open_shell_multiplicity`
marked `supported`, respectively. The local field adapter is molecular
PolarMACE only. A zero field does not require field support.

Check `geometry.pbc` on both frames against the `boundary` in applicability
and capability records. Any periodic axis activates periodic charge restrictions;
a box with all three flags false is nonperiodic regardless of size. On
`unverified_boundary`, verify the original boundary conditions and weight
selection before comparing. Molecular multiplicity support cannot establish
control over a periodic spin state.

For scoped predictions, check `nonzero_charge` for charged systems and
`magnetic_state_control` for magnetic labels. Conflicting or unverified
capabilities preclude a state match even when both labels agree. Legacy
collinear labels without scope metadata retain their previous comparison
semantics; that does not establish model capabilities. Do not infer a
noncollinear match from element coverage. Arrays of local moments require
separate atom mapping and spin-basis checks; equal arrays alone are not
verified. Use `aligned.frames[].electronic_checks` to identify which state
needs evidence. Keep `geometry_only` diagnostics out of DFT rankings.

Supply the same ordered geometry and constraints
for direct comparisons. Use `aligned_frames` with a DFT-to-ML atom map for
reordered structures. Use the same outward normal and adsorbate group. Declare
`force_floor_eV_A` for model comparisons and `near_zero_ev_per_angstrom` on
mapped frames in eV/Å. At or below the chosen floor, omit direction and sign
claims but keep vector errors. Retain competing geometries if signs disagree,
the normals differ, or height and endpoint evidence conflict. Recheck the
original geometry, label and state on `not_evaluated` or `geometry_only`.

A single initial candidate with competing heights can return `partial`
without a rank or a same-frame force comparison. Inspect
`physical_agreement[].review_branches` by model and reported geometry hash.
For ranked pools, `comparisons[].dft_review.candidate_ids` adds physical
conflicts outside the consensus top K for manual review. This does not
change K, discard other candidates, schedule work or expand the budget.
Only compare a DFT reference with the matching geometry, not multiple
different endpoints under one initial ID. Check
`dft_check.missed_by_all_models` and `consensus_top_k_recall` for shared
ranking failures. They are retrospective, not a calibrated probability.

**From an MLIP screen to a DFT subset (before labels).** For one comparable
pool, keep consensus top K including ties as `kept=true`. Give the other
`dft_review.additional_disputed_ids` their own risk stratum, and sample the
remaining tail too. Do not promote risk controls to kept hits. In a second
`mlip_compare_model_agreement(result_rows=[], screens=[...])` call use
`sampling="stratified_srswor"` and a predeclared `draw` (seed and at least two
rejected per stratum, capped at its size). To review every disputed pose,
use singleton risk strata. Check that all kept plus drawn IDs fit the budget;
never truncate the draw after seeing labels.

For each candidate, bind the score evidence in `source_sha256` and the exact
ordered POSCAR bytes in `structure_sha256`. Preserve weights, head, ordered
geometry, constraints, PBC and DFT recipe separately. Pin `design_sha256` as
`expected_design_sha256` on replay; older designs not binding supplied structure
hashes need review against the original pool before re-pinning.

For a seeded, unpaged draw, `mlip_compare_model_agreement` can prepare
`vasp_input_bundle_compile` calls directly. Before freezing, the simple static
preview route requires `dft_settings_hash` to identify exactly this recipe
(example axes only; do not replace an existing method hash to force a match):

```python
import hashlib, json
axes = dict(periodic_boundary_flags=[True, True, False], kpoints=[3, 3, 1])
recipe = dict(**axes, task_family="static", write=False, defer_potcar=True, prefer_vaspkit=False)
dft_settings_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
```

Replay the original screen with `expected_design_sha256` and add
`static_preview=dict(**axes, project_root=absolute_root, poscar_paths=paths)`.
Use the original candidate ID → relative POSCAR path map; no need to extract
the draw manually. Read `screens[0].static_preview_calls` (up to 32 pending
IDs). Confirm no in-flight or quarantined jobs, check geometry and mask against
the scored frame, and pass each reviewed call unchanged in assist mode.
The ML tool does not open files. The compiler checks `expected_structure_sha256`
against the actual POSCAR. Stop on a mismatch; never update the pin from the
substituted file. Check source and planned hashes and review INCAR and POTCAR
requirements separately. This recipe does not pin a full electronic method.
A preview is not a DFT result. Report unvalidated IDs and recall bounds, not
full-pool recall from the subset.

**Read back a static validation subset.** Save the original unlabelled
`{result_rows:[],screens:[...]}` arguments with the pinned draw and
`static_preview` as a project JSON. In `ml_train_evaluate_predictions` use
`request.operation="screen_static_results_v1"`, `screen_request={receipt_path,
expected_file_sha256}` for that JSON and `static_results={evidence_kind,samples}`.
Set `evidence_kind` to `synthetic` or `replay`. Key samples by selected ID;
each carries `task_id` equal to that candidate ID (declared mapping, not a
scheduler identity), local XML `path` and file `source_sha256`.

For registered VASP collections, instead start with
`static_results={"evidence_kind":"replay","result_refs":{}}` (use `synthetic`
for fixtures) and `validation_follow_up={"remaining_slots":0,"unavailable":"project_tasks"}`.
From `validation_follow_up.project_tasks.matches`, copy a reviewed
`result_ref` for each original draw ID into `result_refs` keyed by that ID.
These are project-scoped **collection events**, not task names. If the latest
event lacks a reference, use an explicitly retained collect event or
reconcile the task; a completed job alone is not a label. Keep the same
refs across sessions. A retry cannot substitute different bytes. Only
terminal, complete static transfers with matching POSCAR and a verifiable
local vasprun.xml are supported. Keep `unavailable="project_tasks"` when
planning to avoid recharging completed tasks with no label.

Inspect `static_observations.observations` first. Compare the actual method,
electron count, potential titles and corrections with the intended reference;
do not choose the first or majority method by default. Reissue with the reviewed
`expected_settings_hash` from that context (not the preview recipe hash) and
`confirmed_valid_ids` for results independently checked against the frozen
validity rule. Re-supply all XML pins each round. Only matching single points
enter `candidates` as final total energy in eV/cell. Read `blocked`,
`audit.missing_planned_validation_ids`, `audit.unvalidated_ids` and
`observed_top_k_outside_kept`. The latter describes observed competitors,
not definite full-pool misses. This does not authenticate runs or POTCAR
bytes, recover relaxation outcomes, or write into a training dataset.

**Review an observed miss for relaxation.** Reopen the same screened
results to recheck the XML. For a rejected member of the observed top K
(including ties), use `observed_miss_relaxation_previews[id]`. Compare
`static_source` (XML path, digest, event when present, energy and method)
with the intended conditions. Send its sibling `preview_call` unchanged to
`chem_compute_call_tool` in assist mode. This checks the original POSCAR
digest again in a separate, non-writing VASP relax preview, not the XML.
Only PBC, mesh and listed overrides carry over. Check functional, potential,
charge, spin, corrections and constraints separately. Static eV/cell is
not a relaxed energy. No new job, budget allocation or global minimum
is implied. Never reuse the static task or overwrite its files.

**Choose the next validation checks, not a training batch.** On the same
`screen_static_results_v1` request, add e.g.
`validation_follow_up={"remaining_slots":1,"unavailable":{"pose-1":"running","pose-4":"completed"}}`.
Supply 0–32 **uncommitted** single-point slots after spend and reservations.
List every other unavailable candidate (reserved, running, completed, failed
or excluded); use an empty map only after checking. Files alone do not show
what is running. Returned or quarantined attempts are not retried.

Alternatively set `"unavailable":"project_tasks"` to read registered static VASP
tasks in this project (up to 999 VASP records). Check
`validation_follow_up.project_tasks` for matches by exact POSCAR SHA256 even
under different task names. Multiple or uncertain matches stay excluded;
missing POSCAR identity pauses planning. Reconcile unbound tasks, changed
bytes, unregistered work or a truncated project list using a reviewed map.
This neither polls the scheduler nor establishes method agreement or labels.

Review `validation_follow_up.static_preview_calls` and `remaining_after_plan`.
With no usable labels, first resolve the reported blockers. Otherwise finish
the original draw before expanding. An observed top-K challenger outside
the retained set triggers checks of other unvalidated rejects in that same
stratum and first rejection stage. Frozen-design and ID hashes only break
ties; they give no predicted performance. Verify the preview and actual method
separately. Keep these targeted checks outside the original draw's probability
estimates and outside training. The plan neither reserves nor submits jobs;
refresh the status map before reuse.

For held-out force calibration, keep all parent, material, sample, rotation
and source identifiers through splitting. Declare the held-out metals before
fitting. Verify that the training set excludes them. Examine independent
parents per model, metal, facet, adsorbate and spread bin. Read
`holdout_metals` and `other_metals_in_batch` as the declared evaluation split.
`training_exclusion_verified` stays false without the original training records.
Check `advice_withheld_reason` when a rule cannot be supported. A common bias can
survive model agreement. No automatic reweighting or extrapolation follows.

The synthetic example below checks a tie and a missing survival label. The
repeated digits stand for fixture digests only. For real data use verified
digests and carry independently reviewed endpoint labels on the corresponding
same-frame DFT rows. Specify one `survival_rule` per stratum. Do not convert
SCF convergence or an unrelated validity flag to `survived`.

```json mcp=mlip_compare_model_agreement case=facet_survival
{
  "top_k": 1,
  "tie_tolerance_ev": 0.01,
  "result_rows": [
    {
      "comparison_group": "demo", "candidate_id": "left", "model": "toy", "model_ref": "toy-v1",
      "geometry": {"species": ["Al", "He"]}, "status": "ok", "energy_ev": 0.0,
      "charge": 0, "magnetic_state": "nonmagnetic",
      "geometry_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
      "constraints_sha256": "3333333333333333333333333333333333333333333333333333333333333333"
    },
    {
      "comparison_group": "demo", "candidate_id": "right", "model": "toy", "model_ref": "toy-v1",
      "geometry": {"species": ["Al", "He"]}, "status": "ok", "energy_ev": 0.005,
      "charge": 0, "magnetic_state": "nonmagnetic",
      "geometry_sha256": "2222222222222222222222222222222222222222222222222222222222222222",
      "constraints_sha256": "3333333333333333333333333333333333333333333333333333333333333333"
    }
  ],
  "dft_rows": [
    {
      "comparison_group": "demo", "candidate_id": "left", "parent_id": "p1",
      "metal": "Al", "facet": "100", "species_label": "He", "energy_ev": 0.2,
      "status": "ok", "converged": true, "settings_hash": "demo-method",
      "charge": 0, "magnetic_state": "nonmagnetic",
      "independent_label": true, "survival_rule": "same_site", "survived": true,
      "geometry_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
      "constraints_sha256": "3333333333333333333333333333333333333333333333333333333333333333"
    },
    {
      "comparison_group": "demo", "candidate_id": "right", "parent_id": "p2",
      "metal": "Al", "facet": "100", "species_label": "He", "energy_ev": 0.0,
      "status": "ok", "converged": true, "settings_hash": "demo-method",
      "charge": 0, "magnetic_state": "nonmagnetic",
      "independent_label": true, "survival_rule": "same_site", "survived": null,
      "geometry_sha256": "2222222222222222222222222222222222222222222222222222222222222222",
      "constraints_sha256": "3333333333333333333333333333333333333333333333333333333333333333"
    }
  ]
}
```

Inspect `dft_check.models.toy.facet_strata[0].retrospective_screen`. Rank and
select within each metal, facet and species. Both candidates are selected
because of the tie. Spearman correlation is undefined for the tied model.
One endpoint is unknown, so the survival fraction is withheld. In this
fixture, setting the second label to `false` gives 1/2. For real candidates
recover the missing label under the original rule. This fraction counts
selected candidates including ties, without claiming parent independence
or estimating survival outside the supplied pool.

## MLP and MLMD

Keep the original parent, trajectory and rotation group across imports and retries. Each belongs to a single split. A held-out label can be evaluated on its reserved split. Failed or contradictory source and SCF flags block training even when energies and raw forces are present. A numeric zero is a measurement. A missing file, a placeholder method or a boolean convergence surrogate cannot establish one. If `mlp_source_file_required` is returned, restore the original regular file inside the authorized input scope and verify its digest. Reimport the original report to check legacy receipts against these rules.

For `plan_relabel`, declare a positive cost per label in the same units as the budget. Check `excluded_protected_holdout`, `excluded_ineligible` when present and `planned_cost` before requesting labels. A stopped trajectory may still supply earlier good frames. An unconverged NEB can identify geometries for new labels without establishing a barrier. Carry previous plans and verified scoring receipts into the next round.

For the local `ml-train` examples, discover the live tool schema and replace each
`<…>` with a value from this run. Use absolute paths for the project and an
existing, dedicated evidence root containing the receipts and labels to read.
Choose a writable directory under that root for outputs. Send the argument
objects via `chem_compute_call_tool` with the named tool and server `ml-train`.
The SevenNet checkpoint example already includes that envelope. Use the digest
of each actual receipt file and the model digest returned by its fit. Verify the
registered weight digest separately. On mismatch, check provenance before retrying.

For a Slurm resource survey, check `remote_node_status(include_gpu=true, dedupe=true)` and verify actual partition membership. An observed GPU count is a scheduler snapshot. Confirm the adapter, account, software and device binding independently before reporting accelerated training.

For periodic SevenNet or MatterSim use `mlp_transfer_prepare` on grouped partitions, followed by local `mlp_training`. Keep the installed base digest fixed. See [energy alignment](mlp-transfer/alignment.md), [batch checks](mlp-transfer/batching.md) and [silicon example](mlp-transfer/silicon.md). Compare both validation errors with the aligned baseline. Use `mlp_prediction_prepare` with a collected parent and unlabelled periodic ExtXYZ for `mlp_prediction`. Preserve the energy offset, model, training partition hashes and library versions. See `repo:docs/mlp-transfer.md`.

Bind model family/package version, exact weights digest, head/modal, dtype, elements, electronic-state support, device and applicable domain. Do not compare absolute energy offsets between unrelated models. Group same-composition/constraint candidates before relative-energy ranks. Preserve force units and uncertainty definitions. Read [preoptimization-handoff.md](preoptimization-handoff.md) before target-DFT handoff; this retains geometric-baseline, active-force and identity checks.

For training/fine tuning preserve train/validation/test identities, reference theory, energy/force/stress units, normalization and stress sign, loss weights, random seeds and checkpoint selection. Keep trajectories and near-duplicate configurations in the same split to avoid leakage. MLMD must record timestep, integrator, ensemble, thermostat, restart and extrapolation/uncertainty stop criteria. A closed active-learning iteration needs actual selection, reference labels, retraining and independent reassessment; a loop diagram does not establish it.

Use `ml_train_mlp` on `ml-train` with `settings.backend="sevennet"` for a small CPU SevenNet 0.12.1 potential. Supply fully periodic ordered labels with independent parent, trajectory and source groups. Declared electronic states must be neutral singlets. Missing state is unverified. The loss uses energy residuals per atom in eV after any declared atomic references, raw Cartesian forces in eV/Å and tensile-positive stress in eV/Å³. A positive stress weight requires stress on every training frame. The fitted model exposes training composition, volume and neighbor-distance checks. Independent target labels are needed to assess error and applicability. The graph, energy derivatives and ASE calculator use [SevenNet 0.12.1](https://pypi.org/project/sevenn/0.12.1/).

Keep segments of one MD run in the same partition, even after writing
individual ExtXYZ files with new local frame indices and segment IDs.
A textual `source_trajectory_id` header supplies
`bindings[].source.origin_trajectory_ref` when omitted and must agree when
both are given. Use a stable, non-numeric ID such as `md-run-A`; an ASE
number or boolean is not a reliable identifier. Preserve an explicit
`origin_trajectory_ref` header in the binding as before. Check the mother
ID on `dataset_export` before validation. Reimport older affected segments
from their original headers into a new revision; existing receipts are not
rewritten. Separate files without common provenance cannot establish
independence. A single connected group supports descriptive errors only.

For ASE-labelled structures, pass `frames.ase_labels` with one file per split. Each entry has a project path, SHA-256 and ordered `bindings` with frame and group IDs, split and per-frame label source. Bind each source to the file digest and zero-based frame index. The ExtXYZ must carry a per-cell energy, raw `forces` (including forces on fixed sites) and, for stress-trained data, tensile-positive `stress`. A movement mask does not turn projected forces into raw forces. For ASE VASP files see [the XML reader](https://ase-lib.org/_modules/ase/io/vasp.html): `energy` may be the sigma-zero value and `free_energy` the force-consistent electronic free energy. For `bindings[].source.energy_kind="free_energy"` the reader now uses `free_energy` when present. A single `energy` column must already contain the bound quantity; other energy kinds still use `energy`. Use eV for both fields, not eV/atom. Do not pool different method, reference or energy conventions. Check `dataset_export` and MACE `REF_energy` against the original channel. Re-import affected ExtXYZ into a fresh revision and refit; stored receipts are not retroactively changed. Geometry-only trajectory exports first need reference labels. The example uses a receipt from `import_aimd`; replace `frames.imports` with `frames.ase_labels` for labelled ExtXYZ.

The reader checks the original symmetric stress tensor before [ASE ExtXYZ](https://ase-lib.org/ase/io/formatoptions.html#extxyz) converts it to six components. When present, use `energy_unit=eV`, `force_unit=eV/angstrom`, `force_basis=raw`, `stress_unit=eV/angstrom^3` and `stress_sign=tensile_positive`. If conversion is needed, convert the numerical values and metadata together.

For CP2K or QE, discover `md_engine_aimd_run` and `md_analysis_aimd`. Ingest the native trajectory, select committed frames with `static_steps`, then run isolated single-point calculations on the exact selected cell and ordered geometry with the same method. Bind converged labels with `md_analysis_aimd` and pass the pinned report to `import_aimd`. Use one parent and trajectory ID per independent trajectory. Do not mix CP2K and QE energies in one fit solely because the nominal functional matches. If the bound report includes tensile-positive stress in eV/Å³, this is used automatically. An optional manual stress binding must agree with the reported tensor after converting units and pressure sign. A missing tensor stays missing and blocks stress-weighted fitting on that frame. [CP2K analytical stress](https://manual.cp2k.org/cp2k-7_1-branch/CP2K_INPUT/FORCE_EVAL.html#STRESS_TENSOR) · [PWscf stress and force output](https://www.quantum-espresso.org/Doc/INPUT_PW.html#tstress)

Use `operation="neb"` for fixed-cell ASE improved-tangent NEB with FIRE. Keep ordered elements, cell, electronic state and fixed-atom coordinates identical between endpoints. Interpolation follows minimum-image displacements. Inspect `neb_path` for the accepted band, cumulative Cartesian path distance in Å, raw and projected forces in eV/Å, and image energies in eV. The compact reply gives the finite-band energy maximum above the initial image, `peak_interior` and the projected residual. A transition-state assignment requires relaxed endpoints, a converged interior saddle and independent reference evidence. See [ASE NEB](https://ase-lib.org/ase/mep/neb.html).

`request.steps` is the segment length and `settings.steps` is the total iteration budget. Continue with `previous` and the same model and settings. Omitting `request.steps` uses the remaining budget. The checkpoint binds the accepted band to FIRE velocities, timestep, mixing and positive-step count. When a trial fails, inspect `stop`, which includes the rejected iteration and calculation error, and resume from the last accepted band if the error is recoverable. To change a physical input or device, start a new path. The first band must evaluate before a checkpoint can be produced.

Pass that NEB receipt in `plan_relabel.neb_paths`. `neb_candidates` identifies energy-peak and raw-force-peak images and their neighbors. Scored proposals retain `path_triggers`, image index and distance. `local.window_steps` counts image-index separation on that band. Femtosecond spacing applies only to trajectories. The existing selector excludes protected parent groups and geometries. Label selected images through `single_point_feedback`, add the returned receipt to the training partition, and repeat evaluation on the fixed independent trajectories.

For a fresh NEB call, verify `execution_performed` and the accepted path.
An exact cache hit has `reused=true` and `execution_performed=false`.
Check `neb_fmax_ev_per_angstrom` against `neb_fmax_target_ev_per_angstrom`
for the interior images. Endpoints remain stationary in the band. Compare
`endpoint_active_fmax_ev_per_angstrom.initial` and `.final` with the endpoint
relaxation tolerance under the same `fixed_indices`. Large forces on frozen
atoms can remain visible in the raw path. If either endpoint needs further
relaxation, run `relax` separately, verify atom mapping and start a new band.
A symmetric interpolation can satisfy the projected threshold at step zero.
Check the energy profile at a second image count and the climbing image's
mobile forces before interpreting a finite-band maximum. An endpoint maximum
does not locate a saddle.

The H₂ endpoints below illustrate the input format and a short path test.
They are two bond lengths and orientations of one molecule. Check for
distinct minima before attempting a barrier calculation. When a band
approaches the lower distance limit, inspect the last accepted path and
the rejected image. Score a short distance grid with the same model and
electronic state. Project the second atom's raw force onto the bond direction
from the first atom to the second. A stable bond should have outward force
on the compressed side and inward force on the stretched side. If the model
continues pulling inward down to its support limit, stop the path search.
Verify against independent electronic-structure forces and add missing
short-range references before fitting and validating again. A smaller FIRE
step or IDPP interpolation alone cannot repair the force law.
Use endpoints and model references from the same system and method for an
actual path. Bind two distinct fits with a common energy reference for relabeling.

```json mcp=ml_train_mlp case=neb_reaction_path
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "output_dir": "<existing evidence directory>",
  "request": {
    "operation": "neb",
    "model": {
      "receipt": {"path": "<fitted model receipt>", "sha256": "<receipt SHA-256>"},
      "model_sha256": "<model SHA-256>"
    },
    "steps": 4,
    "settings": {
      "trajectory_id": "mlp-neb-round-1",
      "parent_id": "reaction-parent-1",
      "initial": {
        "species": ["H", "H"],
        "positions_angstrom": [[0, 0, 0], [0.76, 0, 0]],
        "cell_angstrom": [[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        "pbc": [true, true, true]
      },
      "final": {
        "species": ["H", "H"],
        "positions_angstrom": [[0, 0, 0], [0.82, 0.12, 0]],
        "cell_angstrom": [[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        "pbc": [true, true, true]
      },
      "electronic_state": {"charge": 0, "multiplicity": 1},
      "internal_images": 3,
      "spring_constant": 0.1,
      "steps": 4,
      "fmax_ev_per_angstrom": 0.05,
      "max_step_angstrom": 0.03,
      "interpolation": "linear",
      "climb": false,
      "candidate_count": 2,
      "fixed_indices": [0]
    }
  }
}
```

```json mcp=ml_train_mlp case=neb_disagreement_relabel
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "output_dir": "<existing evidence directory>",
  "request": {
    "operation": "plan_relabel",
    "segments": [],
    "neb_paths": [{"path": "<NEB receipt>", "sha256": "<receipt SHA-256>"}],
    "comparison_models": [
      {
        "receipt": {"path": "<first fit receipt>", "sha256": "<first receipt SHA-256>"},
        "model_sha256": "<first model SHA-256>"
      },
      {
        "receipt": {"path": "<second fit receipt>", "sha256": "<second receipt SHA-256>"},
        "model_sha256": "<second model SHA-256>"
      }
    ],
    "budget": {
      "max_candidates": 1,
      "budget": 1,
      "cost_per_label": 1,
      "cost_unit": "single_point_label"
    }
  }
}
```

For a registered MACE, SevenNet, NequIP or Allegro ASE model, use the registered `model` form below in `dynamics`, `relax` or `neb`. Keep the exact catalog weight digest. For a deployed NequIP/Allegro calculator also give `species_to_type_name`, `energy_units_to_eV` and `length_units_to_A=1.0` unless registered. The worker keeps the model loaded in its registered Python for the whole segment and rejects a weight-file replacement before publishing the result. It reports actual and requested device, observed CPU fallback operators, timings, and model and runtime identity. A different device, precision or thread setting has a different checkpoint identity. The geometric floor is a collision guard. Calibrated applicability needs independent labels.

MD uses fixed-cell NVE or Langevin NVT. `record_stress=true` requests the native tensile-positive Cauchy tensor in eV/Å³, without the ideal-gas term. Missing stress blocks the segment. Registered MACE, SevenNet, NequIP and Allegro models also support bounded ASE `relax` with fixed cells, and variable-cell `relax` when the model returns stress and the input remains inside the geometric support checks. A force-only model returns a recoverable stress error, so the request can be corrected without pretending that variable-cell dynamics is supported. Use a new run when changing the ensemble or initial structure. If strict MPS reports an unsupported operator, request `mps_fallback=true` for a fresh run or select CPU. An NVT short-segment restart reproduces the random stream and accepted momenta within the same binding.

```json mcp=ml_train_mlp case=registered_mlp_nvt
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "output_dir": "<existing evidence directory>",
  "request": {
    "operation": "dynamics",
    "model": {
      "weight_ref": "mace/mpa-existing",
      "expected_weight_sha256": "<registered SHA-256>",
      "device": "cpu",
      "dtype": "float32",
      "threads": 1,
      "min_distance_angstrom": 1.2
    },
    "steps": 2,
    "settings": {
      "trajectory_id": "silicon-nvt",
      "parent_id": "silicon-pair",
      "geometry": {
        "species": ["Si", "Si"],
        "positions_angstrom": [[0, 0, 0], [2.38, 0.13, 0.06]],
        "cell_angstrom": [[9, 0, 0], [0, 9, 0], [0, 0, 9]],
        "pbc": [true, true, true]
      },
      "electronic_state": {"charge": 0, "multiplicity": 1},
      "ensemble": "nvt",
      "timestep_fs": 0.2,
      "seed": 15,
      "fixed_indices": [0],
      "initial_temperature_k": 20,
      "temperature_k": 50,
      "friction_per_fs": 0.05,
      "record_stress": true,
      "max_active_force_ev_per_angstrom": 50,
      "max_step_displacement_angstrom": 0.03,
      "max_temperature_k": 500
    }
  }
}
```

```json mcp=ml_train_mlp case=registered_mlp_variable_relax
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "output_dir": "<existing evidence directory>",
  "request": {
    "operation": "relax",
    "model": {
      "weight_ref": "mace/mpa-existing",
      "expected_weight_sha256": "<registered SHA-256>",
      "device": "cpu",
      "dtype": "float32",
      "threads": 1,
      "min_distance_angstrom": 1.2
    },
    "settings": {
      "geometry": {
        "species": ["Si", "Si"],
        "positions_angstrom": [[0, 0, 0], [2.38, 0.13, 0.06]],
        "cell_angstrom": [[9, 0, 0], [0, 9, 0], [0, 0, 9]],
        "pbc": [true, true, true]
      },
      "cell_mode": "variable",
      "steps": 1,
      "fmax_ev_per_angstrom": 1,
      "max_step_angstrom": 0.03,
      "stress_fmax_ev_per_angstrom3": 5
    }
  }
}
```

```json mcp=ml_train_mlp case=native_static_label
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "output_dir": "<existing evidence directory>",
  "request": {
    "operation": "import_aimd",
    "report": {"path": "<bound label report>", "sha256": "<report SHA-256>"},
    "energy_reference": "<method-specific energy reference>",
    "bindings": [{
      "frame_id": "<frame SHA-256>",
      "parent_id": "<mother trajectory group>",
      "trajectory_id": "<source trajectory>",
      "split": "train",
      "electronic_state": {"charge": 0, "multiplicity": 1}
    }]
  }
}
```

For QE relaxation, a converged electronic step is not a converged relaxation or an isolated single-point label. Never pair a final trial geometry with the preceding step's energy or forces. A constrained XML force can be zero on fixed sites while the corresponding stdout raw force is nonzero. Do not fill missing raw components with zeros. Use the evaluated frame geometry, match a verified single-point result for that frame, and keep the upstream feedback split and trajectory together. On `aimd_upstream_split_mismatch`, check the original MD binding rather than moving it between training and test. For a two-axis QE surface, inspect `surface_archive` and the original PBC, cutoff, mesh and UPF hashes; archive success does not enable fitting or dynamics.

For Gaussian-smeared QE labels, keep `qe_smearing` in the bound report or standalone feedback. Use `electronic_free_energy_ev` (`free_energy` in EXTXYZ), not a fixed-occupation total. Preserve `qe_smearing=gaussian` and `qe_degauss_ry` in the EXTXYZ header. Check `source.qe_smearing_contract` in the import or `dataset_export` and group by exact input width in Ry, including across `previous_import` rounds. Equal printed widths do not imply equal inputs. Import checks declarations, not the original DFT run. On `incompatible_qe_smearing_contract` or missing evidence, re-import the verified files separately rather than guessing from the method name.

For a candidate from `plan_relabel`, obtain the full standalone result of
`md_analysis_aimd(operation="label")` for the converged single point. Save each
result JSON in the evidence directory and pin its bytes. Supply the original
feedback plan and the candidate's declared parent, trajectory and electronic
state in `bindings`. Keep the static calculation at the planned geometry,
charge and spin. The import checks ordered elements, the zero-based mapping,
cell, positions, force provenance and energy convention against the plan.
A changed geometry or method blocks the import. Re-run the single point or
correct the binding, then retry with a new digest. Keep incomplete imports
and pass their receipt as `previous_import` when remaining labels arrive.

```json mcp=ml_train_mlp case=single_point_feedback
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "output_dir": "<existing evidence directory>",
  "request": {
    "operation": "import_aimd",
    "energy_reference": "<method-specific energy reference>",
    "feedback_plan": {"path": "<relabel plan receipt>", "sha256": "<plan SHA-256>"},
    "single_point_feedback": {
      "method_ref": "<single-point method reference>",
      "energy_kind": "potential_ev",
      "labels": [{"path": "<standalone label result JSON>", "sha256": "<label JSON SHA-256>"}]
    },
    "bindings": [{
      "frame_id": "<candidate frame SHA-256>",
      "parent_id": "<candidate parent ID>",
      "trajectory_id": "<candidate trajectory ID>",
      "split": "train",
      "electronic_state": {"charge": 0, "multiplicity": 1}
    }]
  }
}
```

To check frozen layers, reopen the sample by `frame_ids` in `dataset_export` (or
`dataset_labels`). `items[].cartesian_move_mask` is in geometry order, xyz, true
for a free axis. Null means **unrecorded**, not all mobile. The ASE import
retains explicit ExtXYZ `move_mask:L:1` or `move_mask:L:3`, not constraints
lost before export. Recheck older archives with `ase_label_file`; if the mask
was omitted inspect `ase_review.source_cartesian_move_mask` before revising.
Both labelled and blind ExtXYZ exports preserve recorded mobility. Keep the
raw forces (including fixed atoms); use `get_forces(apply_constraint=False)`.
A static POSCAR preview preserves whole fixed atoms through species reordering.
Partial xyz axes are converted only if the free displacement subspace is
representable by Direct flags; the axis numbers can change. Check
`atom_mapping.output_to_source`, `output_cartesian_move_mask` and
`constraints_transferred`. Nonempty `unmapped_output_indices` means the POSCAR
is incomplete; review `preview_blockers`. A held-out geometry stays held out.

For a **label-free evaluation page**, use the MACE partition example below with
`section="dataset_prediction_extxyz"` and `dataset_split="test"` or `"validation"`.
Save the returned text verbatim and verify `extxyz_sha256`. This omits all REF labels.
Check `reference_context` for the method, energy reference, energy kind and
electronic state. A null state is unknown, not a neutral singlet. Both labeled
and label-free pages carry the bound charge and multiplicity when known.
Confirm the predictor supports this state; returning a header does not establish
that a model actually used it.
The export marks `label_status=unlabeled`. Its `label_digest` joins a prediction
to the original reference, not a new DFT label. Do not import scored pages
as `ase_labels` (including legacy pages with only this digest). For relabeling,
use the actual DFT output, not an edited prediction header.
Run the intended predictor separately, preserving `label_digest` and the exact ordered
geometry on every frame. Frame order may change. For page errors keep one prediction file per page
(up to 16 frames); preserve the page offset, limit and dataset receipt.

```json mcp=mlp_read_receipt case=transferred-holdout
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "request": {
    "operation": "inspect",
    "receipt": {"path": "<dataset revision receipt>", "sha256": "<revision SHA-256>"},
    "section": "dataset_prediction_errors",
    "dataset_split": "test",
    "offset": 0,
    "limit": 16,
    "predictions": {
      "path": "<predictions.extxyz>", "sha256": "<prediction file SHA-256>",
      "model_sha256": "<declared model SHA-256>",
      "columns": "MACE", "energy_kind": "total_energy", "energy_reference": "<same reference>"
    }
  }
}
```

Use `columns="MACE"` for `MACE_energy`, `MACE_forces` and optional `MACE_stress`, or
`"ase"` for calculator results `energy`, `forces` and optional `stress`. Use eV, raw
eV/Å and tensile-positive eV/Å³. Preserve the reference energy kind and zero.
For a paired comparison supply `baseline` with the same fields. Reject stale files,
missing frames or changed atom order; do not replace predictions with REF columns.
Inspect `reports.predictions.metrics.test.overall` and the per-frame records.
Energy residuals are prediction minus reference per atom. Each force component has
one vote. Negative `rmse_delta` favors predictions over baseline; stress comparison
requires complete paired stress coverage on the stress-labelled rows. Scores and
group counts apply only to this page. Do not average page RMSEs or count a trajectory
as independent across pages. Model origin, support and training independence cannot
be verified from transferred predictions alone. Do not tune on test labels.

For revised labels, `frames_with_source_history` counts evaluated frames whose
dataset entries retain earlier source files. Grouping uses those shared file
digests as well as current source, parent, trajectory and geometry links.
Re-exporting one frame does not create independent evidence. Residuals and
the CSV source columns still use the current labels only.

For a **pooled** report set `section="dataset_prediction_summary"` and keep
the same receipt and named split (up to 512 frames; offset 0, limit ignored).
Pass the original single file or a list of 1–64 pinned files for each role
(`predictions`, optional `baseline`, up to 8 MB total per role). No concatenation
or page ordering is needed. Within one role repeat the same declared model,
columns, energy kind and reference on each file. Cover the selected split
exactly once per role. The two roles can partition their files differently.
A duplicate, missing frame or foreign digest blocks the summary, not just that
frame. For lists, inspect `detail.role`, zero-based `file_index` and
`file_frame_index` for duplicate or foreign rows, or `detail.examples` for
missing rows. File SHA-256s pin outputs, not the origin of a model.

```json mcp=mlp_read_receipt case=pooled-holdout
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "request": {
    "operation": "inspect",
    "receipt": {"path": "<dataset revision receipt>", "sha256": "<revision SHA-256>"},
    "section": "dataset_prediction_summary",
    "dataset_split": "test",
    "predictions": [
      {"path": "<part-b.extxyz>", "sha256": "<part B SHA-256>", "model_sha256": "<model SHA-256>",
       "columns": "MACE", "energy_kind": "total_energy", "energy_reference": "<same reference>"},
      {"path": "<part-a.extxyz>", "sha256": "<part A SHA-256>", "model_sha256": "<model SHA-256>",
       "columns": "MACE", "energy_kind": "total_energy", "energy_reference": "<same reference>"}
    ]
  }
}
```

With a list, `prediction_location` on each extreme points back into the input files.
Inspect `reports.predictions.largest_absolute_errors`: `split_index` is zero-based
in export order, not prediction file order. Use it as the offset with limit 1
for `dataset_export` on that same split and receipt. The reported energy residual
keeps its sign even though its magnitude determines the largest deviation.

If the original `validate` or `fit` JSON receipt already stores predictions, use
its pinned file directly instead of exporting or scoring again. The outer
`receipt` below is the matching **dataset revision**, not the model. Each role
must cover every active label of the named split once. An evaluation can also
contain the other holdout split. Failed or missing selected records, changed
labels and mismatched conventions do not yield partial scores. Read
`records` (validate) or `validation_records` (fit) on the original receipt at
the reported zero-based `file_frame_index` to diagnose a row. Comparisons
recompute residuals from saved numbers; they do not certify model origin or
allow reuse of test data as training labels.

```json mcp=mlp_read_receipt case=saved-holdout
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "request": {
    "operation": "inspect",
    "receipt": {"path": "<dataset revision receipt>", "sha256": "<revision SHA-256>"},
    "section": "dataset_prediction_summary",
    "dataset_split": "test",
    "predictions": {"evaluation_receipt": {"path": "<validate receipt>", "sha256": "<validation SHA-256>"}},
    "baseline": {"evaluation_receipt": {"path": "<fit receipt>", "sha256": "<fit SHA-256>"}},
    "export_format": "csv"
  }
}
```

For a submission review, distinguish the largest frame component RMSE from
the largest individual atom's vector error. In the pooled report inspect
`largest_absolute_errors.max_force_vector_error_ev_per_angstrom.peak_atom`
for the latter. This includes the Cartesian position in Å, reference, prediction
and prediction minus reference in eV/Å. Indices are zero-based: `geometry_atom_index`
is the atom in the original dataset geometry, `stored_force_index` is the
corresponding row of its stored force array. Where available,
`upstream_label_atom_index` records the original AIMD label order.
For constrained structures also check `movable_force_scope` and
`largest_absolute_errors.max_movable_force_vector_error_ev_per_angstrom`.
This peak uses only recorded free Cartesian axes; check
`peak_atom.movable_error_ev_per_angstrom` alongside its raw vector.
Unrecorded and fully frozen frames have no movable peak. The raw extrema
remain available (also in the CSV). These are already labelled held-out
cases for review, not new training points or proof of model independence.
Pass that role's `geometry_request` unchanged to `mlp_read_receipt` to retrieve
the distinct extreme frames by identity, not by page offsets.

For a diagnostic rerun on specific **validation or test** structures, copy
`geometry_request`, keep the pinned receipt, split and ordered `frame_ids`,
and change only `section` to `dataset_prediction_extxyz`. This omits the
reference labels. Check the **whole** selection (up to 128 IDs); page it
in groups of at most 16 with `offset` relative to that list. Read the returned
file using `dataset_prediction_errors` with the same IDs, offset and limit,
plus the pinned `predictions`. The response has `scope="selected_frame_ids"`;
`total` is the selection size. CSV `split_index` still locates the original
split row, while `prediction_file_frame_index` locates the file row, both
zero-based. A subset chosen after inspecting errors is not a new blind test.
Do not tune on it or pass the selection as `dataset_prediction_summary`.

For **static geometry review** of that same selection, set `seed_preview`
on the `dataset_prediction_extxyz` request, for example
`{"task_family":"static","periodic_boundary_flags":[true,true,true],"kpoints":[1,1,1]}`
for a synthetic periodic cell. Supply the actual sampling axes and mesh.
Match the returned item by frame ID and label digest. In its `structure_review`,
`atom_mapping.source_to_output[geometry_atom_index]` gives the zero-based
POSCAR row. Use `output_to_source`, `output_to_stored_force` and, when recorded,
`output_to_upstream_label` to trace the row back. Verify `origin` against the
source file digest and frame index. Add a fresh project `workdir` to
`application_plan.preview_parameters` and pass to `vasp_input_bundle_compile`
unchanged for a read-only input preview. Unknown charge/spin, charged or
non-singlet states return POSCAR text and blockers instead. Original constraints,
potentials and electronic settings are not transferred. Do not use this review
as a new independent validation, a training label or permission to submit.

Set `export_format="csv"` on either error request for `value.export.content`;
verify its UTF-8 SHA-256. Each model role has **one row per frame**, with the
peak atom, not one row per atom. Do not estimate component RMSE by averaging
peak errors. Missing stress is blank. Text prefixes `id:` and `sha256:`
keep identifiers stable in spreadsheets. Reading the table does not run a
model or authorize holdout reuse.

For an external MACE comparison, first use `revise_dataset` to publish the
common, leakage-checked split. Read one split at a time from the revision
receipt with `mlp_read_receipt`. Verify each `extxyz_sha256` and append pages
in `next_offset` order, up to 16 frames per page. The response includes the
dataset digest and a frame-to-label digest map. The XYZ uses `REF_energy`
(total eV), ordered raw `REF_forces` (eV/Å), and tensile-positive
`REF_stress` (eV/Å³, xx yy zz yz xz xy). It retains `config_weight` and
exports Cartesian columns at ASE's eight decimal places. A missing stress
tensor is absent in ExtXYZ and counted as `missing_stress_frames`. Require
complete stress coverage before a paired stress-training comparison.

```json mcp=mlp_read_receipt case=mace_dataset_partition
{
  "project_root": "<local project>",
  "artifact_read_root": "<existing evidence root>",
  "request": {
    "operation": "inspect",
    "receipt": {"path": "<dataset revision receipt>", "sha256": "<revision SHA-256>"},
    "section": "dataset_mace_extxyz",
    "dataset_split": "train",
    "limit": 16
  }
}
```

**Audit an archived ASE export before reusing it.** In the request above, or in
`dataset_export`, add `"ase_label_file":{"path":"<original.extxyz>","sha256":"<original file SHA-256>"}`.
Use the original **input**, not a MACE export. One named split and one source
file per checked page. Group mixed pages by `items[].source_sha256` and request
the corresponding `frame_ids` explicitly. Original `source_frame_index` is
zero-based; neither page order nor a filename establishes identity.

- Without the source, `ase_review.status=not_rechecked` leaves historical
  exports available but does not verify the energy column.
- With the pin, compare `items[].ase_review` and the archived label digest.
  `matches_energy_instead_of_free_energy` indicates the other stored energy
  column matches while the requested free energy differs and the remaining
  label fields agree. A different context or geometry is not that diagnosis.
  A match verifies only this page against the specified source and binding.
- A checked MACE page with mismatches returns `export_withheld=true` and no
  training file. Inspect `ase_review.changed_frame_ids` using `dataset_export`;
  unaffected IDs can be checked separately. Restore the exact source bytes
  on a digest error. The inspection does not edit data, retrain a model or
  certify a previous fit. Rebuild affected labels separately before use.

**Check a potential on that frame without a dynamics candidate.** In
`mlip_compare_model_agreement` set `result_rows=[]`. For each `aligned_frames`
row use `dataset_reference={item,state}` instead of `dft`. Pass one intact
`dataset_export.items[]` as `item` and use its `frame_id` as `candidate_id`.
Keep the review above: a reported mismatch prevents comparison of that item.
The label digest checks consistency, not authenticity. Supply `state.active_mask`
in exported geometry order from the original constraints, never inferred from
zero forces. Give the matching charge and magnetic state when known. Use
`mask_basis` on row and both sides for partial masks. Supply `ml` with its
own geometry, mask and raw forces, and `atom_map[i]` mapping exported geometry
index i to ML index. The label's own force permutation is applied separately.

To obtain `ml` without retyping force vectors, set `initial_force_ids` to up
to 16 distinct manifest IDs on `chem_compute_project_structure_screen` or
`vasp_modeling_structure_screen_preview` (`mode=execute_local`, ASE EMT or
local MLIP with no optimization). Use the export's frame ID as the candidate
ID when constructing the manifest. Pass `initial_predictions[id]` unchanged
as `ml`; do not infer spin or copy the DFT electronic state. The receipt
records raw forces, including fixed atoms. Check `screening_source` against
the original receipt's `output_sha256`, manifest, structure, ordered atom IDs
and force hashes. Digest checks detect edits, not false provenance. No
endpoint substitution, DFT calculation or independent state verification
is implied. Without this option the EMT screen still returns only energies.
For registered local MLIP single points the worker must return ordered species,
cell, PBC and Cartesian coordinates matching the manifest (position tolerance
1e-10 Å for fractional conversion). A different geometry, projected forces or
conflicting explicit units cannot be relabelled with the requested snapshot.
Check the selected MACE head as well as the weight digest. Align by frame ID
and source index, not the page position of a dataset shard.

Read `groups.all.vector_rmse`, `max_vector_error`, `direction_comparable_n`,
`mean_cosine` and their `active` counterparts. A small net force error can
hide opposite atom errors. `model_energy_ev_per_cell` and
`dataset_ref.energy_ev_per_cell` are separate values, not a residual across
different reference zeros. These rows are observations, including for the
training split. Do not count them as independent validation or pool them
with a ranking panel.

With the MACE 0.3.16 interpreter and three separately saved partitions, the
periodic H₂ smoke case uses the following arguments in an isolated evidence
directory. Set the atomic reference for the actual method and species. The
test partition is used only after training. The native MACE checkpoint
resumes at an epoch checkpoint. Reuse an identical configuration and
`--restart_latest` for an intact checkpoint. Use only a model created in
your trusted training directory and verify its digest before reloading it.
This short CPU test checks the label and prediction interface. It does not
establish H₂ accuracy or GPU or optimizer equivalence between frameworks.
[MACE training guide](https://mace-docs.readthedocs.io/en/latest/guide/training.html)

```sh
python -m mace.cli.run_train --name=h2 --device=cpu --train_file=train.xyz \
  --valid_file=validation.xyz --seed=9 --max_num_epochs=4 --batch_size=1 \
  --valid_batch_size=1 --num_interactions=1 --hidden_irreps=4x0e --max_ell=1 --r_max=3 \
  --E0s='{1: -13.6}' --loss=stress --energy_weight=1 --forces_weight=1 --stress_weight=10 \
  --energy_key=REF_energy --forces_key=REF_forces --stress_key=REF_stress
python -m mace.cli.eval_configs --device=cpu --compute_stress --configs=test.xyz \
  --model=h2.model --output=predictions.xyz
```

NequIP 0.6.2 can read the same three files. For the unweighted smoke case,
set `dataset=ase` and `validation_dataset=ase` with their own file names.
Use `dataset_key_mapping` and `validation_dataset_key_mapping` equal to
`{REF_energy: total_energy, REF_forces: forces, REF_stress: stress}`.
Include `PerSpeciesRescale` before `StressForceOutput` in the
`model_builders`. Set `per_species_rescale_shifts` in the declared
type order and include the stress term in `loss_coeffs`. This comparison
uses unit sample weights. The unweighted NequIP configuration does not
apply MACE's `config_weight` metadata. Run `python -m nequip.scripts.train
config.yaml`, then `python -m nequip.scripts.deploy build --train-dir
results/run deployed.pth` on your own training directory. Use that
deployed artifact and its digest for ASE scoring on the test split.
[NequIP 0.6.2 native configuration](https://github.com/mir-group/nequip/blob/v0.6.2/configs/example.yaml)

For MACE 0.3.16 ScaleShiftMACE the ASE worker loads the checkpoint on CPU,
then evaluates in float32 on MPS, including the per-atom diagnostic.
The cell volume uses the absolute scalar triple product. SevenNet 0.12.1
uses [scatter addition](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_add_.html)
for [sum reductions that include the destination](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_reduce_.html).
These operations work with `mps_fallback=false` in scoring, short relaxation,
registered NVT and NEB. The example below permits CPU fallback for other
unsupported operations. Other MACE model classes may run entirely on CPU
when fallback is allowed. Compare against the same CPU weights with
explicit float32 and report `device`, `requested_device`, `mps_fallback`
and `runtime_resources.mace_node_energy_dtype` when available. When an MPS score is reused
without loading the model, `records[].evaluated_device` identifies where it
was computed. Use `dry_run=true` to verify the selected input and model
without starting a calculator. For CPU-only execution, set both `device="cpu"`
and `mps_fallback=false` before setting `dry_run=false`. A preview cannot
confirm MPS availability. Pin `expected_weight_sha256` to the verified digest
when comparing devices.

```json mcp=mlip_score_structure case=registered_mace_mps_fallback
{
  "execution_site": "local",
  "structure": "<project structure>",
  "project_root": "<local project>",
  "weight_ref": "mace/mpa-existing",
  "device": "mps",
  "dtype": "float32",
  "mps_fallback": true,
  "record_stress": true,
  "dry_run": false,
  "threads": 1
}
```

Set `checkpoint_every_steps` to persist completed optimizer updates, including the current permutation and sample cursor, partial epoch loss, Adam, StepLR and both random states. Repeat the identical request in the same output directory. Optionally provide `optimizer_resume={path,sha256}` with an independently retained step receipt. The pin verifies that the checkpoint belongs to the request. If the latest checkpoint in the old directory is damaged, use a fresh output directory and set `artifact_read_root` to the evidence scope containing the earlier good checkpoint. Pin that good checkpoint with `optimizer_resume`; the original artifacts remain available for inspection. Review `training_recovery.resumed_optimizer_steps`. A new training dataset or altered seed is a different fit. Short runs can checkpoint every update. For larger runs choose an interval that bounds both repeated work and the number of snapshots written.

```json mcp=ml_train_mlp case=sevennet_step_checkpoint
{
  "server": "ml-train",
  "tool": "ml_train_mlp",
  "arguments": {
    "project_root": "<local project>",
    "artifact_read_root": "<existing evidence root>",
    "output_dir": "<existing evidence directory>",
    "request": {
      "operation": "fit",
      "frames": {"imports": [{"path": "<import_aimd receipt>", "sha256": "<receipt SHA-256>"}]},
      "settings": {
        "backend": "sevennet",
        "seed": 11,
        "epochs": 3,
        "learning_rate": 0.004,
        "learning_rate_decay": {"step_size_epochs": 1, "gamma": 0.8},
        "force_weight": 1,
        "stress_weight": 10,
        "min_distance_angstrom": 1.4
      },
      "checkpoint_every_steps": 1
    }
  }
}
```

Use the fit receipt and model digest with `score`, `validate`, `relax` or `dynamics`. The receipt carries numeric weights for the versioned architecture. Keep the same SevenNet and dependency versions for reload. Start a short fixed-cell segment with explicit velocity seed, force and displacement limits. Check drift for NVE and momenta and thermostat RNG recovery for NVT. Pass the segment and at least two distinct model receipts to `plan_relabel` for bounded disagreement sampling. Bind returned labels to that plan with `import_aimd`. Fine-tune with a same-architecture `initial` receipt and training-only feedback, then validate against an independent or explicitly protected panel. Preserve the previous fit for rollback.

For a trusted Allegro 0.3.0 artifact deployed with NequIP 0.6.2, use the local `mlip_score_structure` deployed NequIP example with the Allegro registry reference. Supply the complete chemical-symbol to deployed-type mapping, energy conversion to eV and length conversion 1 for Å coordinates. The force and stress result follows ASE signs and units. Inspect each record's `deployment` for the type order, deployed version metadata and declared conversion factors. Missing exporter metadata stays unknown. A raw training checkpoint cannot seed this route. After a digest or type mismatch, restore the trusted deployed file and verify the selection before retrying. The isolated test deploys untrained Allegro weights and compares analytic derivatives with finite differences. [Allegro 0.3.0 model configuration](https://github.com/mir-group/allegro/blob/v0.3.0/configs/example.yaml)

Use `mace` with task family `mlp_training` for local MACE fitting from three prepared extxyz partitions. It runs MACE training, saves a validation-selected model and checkpoint, and reloads the model for test evaluation after training. Group fields and a pair-distance screen reject cross-split contamination. The collected result binds label source, dataset hashes, versions, device and model reference. CPU, a reserved RTX 5060 and CPU fine-tuning were executed with the public analytic MACE regression dataset. Set `CHEM_COMPUTE_LOCAL_MACE_EXECUTABLE` to the dedicated MACE interpreter. Current support and required keys are documented in `repo:docs/mace-training.md`.

Use the optional `committee` configuration of `mace-mlmd` to run ASE dynamics on the mean MACE force. Supply digest-bound compatible members and explicit force-disagreement threshold, minimum step separation and candidate count. The force disagreement series and source-bound geometry-only candidates can guide reference calculations. Calibrate the disagreement threshold with independent labels and check overlap with existing training data. See `repo:docs/mace-dynamics.md` for the metric, configuration and sample outputs.

For Slurm CPU MACE training, use the configured remote Python and any site module required for the environment. Reserve one node and zero GPUs, and set the requested CPU thread count, memory, partition and run limit. Use the shared prepare, submit, status, collect and analyze actions. Verify scheduler completion and the collected worker, model, checkpoint and metrics. See `repo:docs/mace-training.md`.

For CUDA MACE fitting, reserve one GPU per rank on one node. Use the site's Runtime profile for Slurm. Check global and per-rank batch sizes, exact shard coverage of training and validation, job allocation, unique device UUIDs, optimizer steps and parameter digests. Keep optimizer recovery and final testing single-process. The local CPU equivalent needs a working Gloo transport. See [distributed training](mace-evaluation/distributed.md) and `repo:docs/mace-training.md`.

For a full-periodic committee candidate, use the source-bound CP2K `ENERGY_FORCE` input builder and shared `single_point` lifecycle. Use `training_dataset_preview` and `training_dataset_export` with converged, method-bound energy and force labels. Keep labels derived from the same MLMD trajectory in a single partition via the exported `source_trajectory_id` group key. See `repo:docs/mace-dynamics.md`.

Use `mace_reference_splits_schema` then `mace_reference_splits` with a single complete exported group, explicit origin assignments and the export SHA-256 as `training.label_source`. Inspect the duplicate report. Use the returned directory for training. For project fine-tuning supply the analyzed parent task ID and its model SHA-256. Compare the two analyzed tasks through `mace_training_compare` on identical test bytes, reference method and units. Keep model selection on validation data. Check external pretraining overlap separately. See `repo:docs/mace-training.md`.

Choose one declared validation metric and statistic before comparing fitted models. Use `mace_model_select` to rank the reloaded models on identical validation bytes and a fixed reference and test identity. Save a new report and pin its SHA-256. Check previous evaluations and external pretraining overlap. Only then use `mace_final_test_prepare` with `mlp_evaluation`, or start the persistent `mace_final_test` workflow. Read `mace_final_test_result` after collection and analysis. Never use test scores for promotion. See `repo:docs/mace-training.md` and the `mace-evaluation` scientific guides.

The reference-split operation binds the complete DFT declaration, training group, energy reference, label units and test digest to training and model receipts. Compare and fine-tune project models on that identity. Use `mace_reference_update` to append newly collected reference labels to the parent's training partition and preserve validation and final test bytes. Its training reports validation metrics only. Use `mace_committee_prepare` to assemble analyzed project models for further sampling with the same reference identity. See `repo:docs/mace-training.md` and `repo:docs/mace-dynamics.md`.

For one automated update, use `chem_compute_ops.mace_iteration.run_mace_iteration` with a fresh iteration ID, analyzed reference tasks and their group or a project-local export artifact with its digest. Provide peer models, initial structure, dynamics and resource budgets. Set validation RMSE limits if the scientific plan requires a stop before sampling. Inspect both task IDs on timeout or uncertain submission. Never retry blindly. The new model is the first committee member. The iteration stops after local sampling and does not dispatch another round of reference jobs.

For a bounded series, use the native MACE active learning dialog or `chem_compute_ops.scientific_workflow.start_scientific_workflow(client, project_id, "mace_loop", parameters, max_concurrent_plans=limit)`. Read `mace_candidate_plan_schema` and `cp2k_candidate_prepare_schema`. Match the analyzed full-periodic sampling task to the ordered parent and peer model hashes. Choose a converged CP2K single-point template from the same method group or supply the explicit method and dependency directory. Preview candidates, check the duplicate count and specify each round's label budget, seeds and sampling parameters. Supply an isolated Slurm label site. See `repo:docs/mace-training.md`.

Use 1–6 concurrent CP2K labels within the site's aggregate resource budget. The default is one. The ordinary Runtime records independent label branches and collects in selection order before refitting. A failed label blocks the refit while other submitted jobs drain. Inspect the same workflow ID after detaching. The synchronous `run_mace_loop` remains a foreground helper.

Keep the validation and test files fixed. Only converged energy and force labels enter the training update. A validation limit stops the next sampling segment. New velocities start each segment from the last geometry. Report every round's errors, label IDs and termination reason. Committee disagreement needs independent calibration. Verify all task IDs before proceeding after a timeout, unknown submission or interrupted controller.

Use `mace_resume_prepare` or the desktop training dataset dialog for an analyzed project's selected optimizer checkpoint. Supply the parent task ID, additional epochs and a fresh directory. Keep the original partitions, seed, device type, foundation model and package versions. Verify the first new epoch and optimizer steps in `continuation`. Uncollected scratch checkpoints from interrupted jobs remain unsupported. Use a new fine-tuning task when labels change.

For interruption recovery, set `recovery_interval_epochs` to a positive number of epochs before training. Keep it within the planned segment. Observe `status` with `include_progress=true` or use the training monitor. Validation progress can reach 100 percent before execution finishes. After a confirmed cancellation, failure or timeout, collect `training-recovery.zip`. Check the job ID and the archive against the original inputs and worker. Use `mace_recovery_prepare_schema` and `mace_recovery_prepare` with the parent task ID, a fresh output directory and the requested number of additional epochs. After execution, verify the restored model, optimizer, scheduler and sampler, the first epoch and the selected checkpoint step. Keep validation separate from the fixed final test. See `repo:docs/mace-training.md`.

Use `mace_validation_curve` for one to eight training tasks. Overlays require identical validation data and bound reference identity. Inspect each selected checkpoint separately from its last reported epoch. The active learning dialog maps the legend to checked tasks in list order. The training dataset dialog retains the pairwise comparison and the separate held-out table.

## General ML

Use `ml-train/ml_train_evaluate_predictions` with `operation="grouped_regression_v1"`. Supply the descriptor columns, units and sources explicitly. For CSV input see the `grouped-csv` example in SKILL.md. Optional `select_k` uses training-fold data only.

Choose descriptors consistent with periodicity, composition and target. Fit transforms, imputation, feature selection and scaling only on the training fold. Match grouped/time splits to the scientific generalization question. Report baseline, cross validation and held-out metrics with units and subgroup uncertainty. Classification needs class balance and appropriate decision metrics; regression needs residual and extrapolation checks.

Compare group validation to the training-median baseline and inspect per-row range flags. Use the actual tool schema for model-specific options. The following background notes describe methods, not additional registered tools or request fields.

Keep [source groups](grouped-regression/validation-groups.md) intact. For externally prepared [RDKit 2D descriptors](grouped-regression/molecule-rdkit.md) or [element statistics](grouped-regression/material-composition.md), record descriptor order and versions, group repeated structures and investigate missing properties.

For limited fit budgets, keep fold identities, feature order and actual trial order. Use [expected improvement](grouped-regression/bayesian-selection.md) on training groups only. Note [limits of a budgeted search](grouped-regression/search-example.md); never tune or rerank using test labels.

For interpretable equations see the `sissopp-grouped-fit` example in SKILL.md. The supported fit families are `model_family="sissopp"` and `"pysr"` with their configured runtimes; [SISSO](grouped-regression/sisso.md) and [genetic programming](grouped-regression/genetic-programming.md) background notes use other conventions. To verify a completed SISSO++ report without running a fit, use `sissopp_inspection`, then [apply the frozen formula](grouped-regression/formula-replay.md) to unlabelled data with `predict_grouped_v1`. Never execute expression strings or use test error to choose a formula.

Set `shap` with explicit `seed`, `max_background` and `max_explanations` only for post-fit interpretation. Check [background IDs and additivity](grouped-regression/shap-background.md), [replay the fitted model](grouped-regression/model-audit.md) and report held-out group coverage separately. To index these guides use `services_search_import` with `format=scientific_guides`, `source=grouped-regression` and query its returned index ID. Report the actual source hash and assumptions.

SHAP is an explanation of the fitted model under stated background assumptions, not causality. SISSO/symbolic regression require dimensional consistency, explicit operator/search bounds and independent validation. Bayesian optimization must preserve candidate constraints, evaluated points and acquisition/uncertainty definitions. Discover which execution backends exist; do not report these methods as implemented merely because this Skill covers their scientific use.
