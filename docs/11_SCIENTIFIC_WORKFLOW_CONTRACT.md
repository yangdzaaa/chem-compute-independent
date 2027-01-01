# 11 Scientific Workflow Contract

## Purpose

Scientific workflows may be redesigned systemically. This document defines how redesign is governed so that scientific choices remain explicit, testable, and reviewable.

## Local campaign handoffs

Call `chem_compute_campaign_plan_followups` with `task.task_id`, a passing
`task.gate.status` without warnings, `task.task_family` and `task.handoff`.
Read `required_followups[0]` on success or `caveats` on BLOCK. This operation
can also read expressly supplied local output files. Source references are caller supplied and no jobs run.
See the executable [request examples](../packages/chem_compute_core/tests/test_campaign_handoffs.py).

* Use `periodic_review` with an OUTCAR summary, static assessment, static family
  response or project free-energy receipt as the handoff. Preserve the outer
  decision. A historical sigma-zero energy alone cannot establish a free energy
  or bind a frame. For closed kinetics pass the original free-energy response
  directly to `task.handoff.free_energy` with `task.task_family=microkinetics`.
* For an open surface step replace `forward_barrier_ev` with `neb` containing the
  full `vasp_neb_qualify_barrier` report under `report`, endpoint names `initial`
  and `final`, `method_version`, `reference_state` and `tolerance_ev`. Only a
  reviewed harmonic barrier between two equally occupied surface states is
  eligible. The caller supplies the standard state. The prediction carries
  electronic and thermal terms separately and has no constant-potential claim.
* For multiple requests use `task.task_family=bridge_batch` and `task.items`
  containing the complete tasks with unique IDs and individual gates.
  Read `rows`, then resend the items with `task.detail_ids` for selected details.
  Correct failed inputs and repeat. Only small successful inline results are
  cached in the same server process (2048 entries, 32 KiB each).
  Set `task.refresh=true` for full recomputation.
  Set `task.changes_only=true` to obtain a full baseline, then resend the complete
  batch with `task.since_token` set to the previous `snapshot_token`. A matched
  baseline returns changed rows and `removed_ids`. Failures and totals cover
  the entire batch. Requested details are returned even for unchanged rows.
  The process keeps 16 snapshots of up to 2048 items. An unavailable baseline
  returns all rows. A null token means the batch exceeded the snapshot limit.
  For cross-process replay add stable `project_id`, `source_ref` and `batch_ref`
  to the initial full request with `changes_only=true`. Subsequent processes
  must share the same private `CHEM_COMPUTE_EVIDENCE_ROOT`. Keep those fields
  and send `since_token` plus `changes` (complete new or replacement tasks,
  or an empty list) and optional `removed_ids` in place of `items`. Missing,
  incompatible or altered snapshots require full input. Each token identifies
  an immutable versioned snapshot including inputs and details. Concurrent
  edits produce separate snapshots. Failed items and external file references
  are checked again. Rotate the source reference when upstream context changes.
  Version 5 snapshots require a fresh full request when migrating from version 4.
* For matched costs use `chem_compute_campaign_evidence_matrix` once. Set
  `paired` to the ML `aligned` object including its export digest and add
  `from_tasks=true` alongside the digest. Supply `tasks` with matching origin
  fields, arm, hardware, system ID, attempt, task record and scheduler receipt.
  Include analysis receipts when available. Set `efficiency.closed=true` only
  for a complete window. In `efficiency.workflows` supply id, stages (system
  IDs) and currency. A null upper bound leaves the final cost or duration
  unknown. The lower bound counts observed charges or elapsed span.
  Supply `observed_s` for an unresolved attempt to include the latest observation
  in the elapsed lower bound. Use the same clock as `prepared_s` and `accepted_s`.
  See [receipt and replay examples](../packages/chem_compute_core/tests/test_bridge_replay.py).
  Include the preparation response's `lineage` on a final-geometry retry.
  The parent must be the preceding attempt of that system. The retry cost
  already contributes to total spend. Geometry readback gives no estimate
  of saved electronic iterations or avoided cost.
* For historical receipts pass `efficiency.history` with the manifest's
  `inputs` list, `receipts` and `snapshot` as decoded TSV rows. Use `detail_ids`
  for selected job IDs and `allocations` for verified final accounting rows.
  The metal, facet and species come from paths such as `Cu_FCC111/01_NO3`.
  Snapshot states describe the archive only. Missing CPU hours stay unknown.
  Paired differences describe observations and do not establish causal savings.

* For `md_interface`, give trajectory and topology references (`source`, `topology`),
  `length_unit` (nm or angstrom), three PBC flags in `pbc`, `center` and `neighbors`
  as particle IDs, `cutoff_angstrom`, `equilibrated_after_ps` and `target` (dft or aimd).
  Each of the `frames` carries `time_ps`, ordered `particle_ids`, `symbols`, Cartesian
  `positions` and row-vector `cell`. Each retained frame has equal weight. The earliest
  frame with the modal minimum-image neighbor count supplies the POSCAR. Ties favor
  the first observed count. Check the cell and boundary conditions before use.
  Set `resolve_elements` to e.g. `["C","N"]` for a matching neighbor selection
  to choose by joint composition. These are per-frame atom contact counts.
  Molecular concentrations and reservoir activities require independent evidence.
  Optional `exports` include cp2k SUBSYS, qe geometry cards (ibrav=0), plumed
  distances, or isolated xtb, crest and pyscf inputs with explicit `charge` and
  `spin` (2S). Supply all method settings separately.
  For an isolated PySCF single point, keep the handoff and the selected
  `required_followups` entry. In the same session, discover and call
  `local-runtime.local_run_python_env` via `chem_compute_call_tool` with an
  authorized, fresh absolute workdir and a registered environment containing
  PySCF. MCP does not install it. Use an isolated environment without user
  configuration and trusted library code, not a project script. Pass the serialized
  `entry.fragments.pyscf` and the explicit model as data in `args`, never as
  source text. Arguments can appear in process receipts. Do not substitute
  this route for a requested Gaussian or ORCA calculation.
  For the closed-shell RKS example in
  [the MCP integration test](../packages/chem_compute_core/tests/test_external_handoff.py),
  build a PySCF molecule with `parse_arg=False` and `verbose=4`, write a new
  log exclusively, check SCF convergence, and return its SHA-256, PySCF
  version and energy in stdout. On successful execution, set
  `handoff.output_files.pyscf` from the artifact path, log `sha256`,
  `entry.fragment_sha256.pyscf` as `fragment_sha256`, and actual `exit_code`.
  Repeat the handoff and compare `observations.pyscf` against the requested
  model and energy. A matched printed input checks geometry, charge and spin;
  terse logs lack that check. Neither establishes a minimum or a free energy.

  For local xTB or CREST single points use the exported XYZ as `input.xyz`, followed by
  the returned args and `--sp`. Pass `single_points` keyed by xtb or crest
  with input_sha256, exit_code, stdout and stderr. The parser checks the
  supplied digest against the selected geometry and reports total energy in
  Hartree. This does not establish thermochemistry or conformer convergence.
* For `microkinetics`, pass a `chem_compute_project_free_energy` result as
  `free_energy`. Include trajectory and balance checks, evidence references,
  `site`, `charge`, `reference_state` and `imaginary_modes` in the upstream states.
  Use a common composition and reference for every minimum and saddle.
  Set `initial` to the normalized coverage mapping, `time_s` to elapsed seconds,
  and each entry in `steps` to reactant, product and ts state IDs with
  `verified_endpoints` and `connectivity_evidence`. The closed unimolecular
  model uses Eyring rates with unit transmission. Optional `observations`
  accept a CatMAP coverage_map at a unique descriptor or Cantera coverages at
  the same time and initial conditions. Provide species order, source and
  matching conditions. Residuals use the local generator. No steady-state
  or turnover claim follows from a finite-time endpoint.
* Query spatial kMC with `task={"task_family":"microkinetics","schema":"lattice_kmc"}`.
  For a gated run set `handoff.model` to `lattice_kmc` and provide `handoff.document`
  and `handoff.options.event_budget` per replica. If status is `partial`, pass
  `required_followups[0].checkpoint` back as `handoff.checkpoint` with the original
  document. Check production windows, sampling and lattice size separately.
* For open `microkinetics`, set `handoff.model` to `open`. See the
  [competition and transfer cases](../packages/chem_compute_core/tests/test_open_kinetics.py).
  Use standard Gibbs energies `g_ev` per species and `forward_barrier_ev` per event
  from the listed standard reactants. Every species and step must share a
  temperature, method and reference convention. Keep pressure contributions
  out of these energies. Fixed reservoirs have empty `sites` and either a
  dimensionless activity or ideal gas pressure and standard pressure in bar.
  Surface species include vacancies with empty formulas. Give the integer site
  occupancies, initial amounts and pool capacities per common reference site.
  The ideal surface activity equals this dimensionless amount. All kinetic
  coefficients use this same normalization. Reverse barriers follow from
  stoichiometric Gibbs differences. The BDF endpoint reports signed reservoir
  production per reference site per second and the largest absolute surface
  derivative. Check multiple times and initial states before claiming steady
  state. External transport, lateral interactions and site correlations
  require separate models.
* The [MD coupling example](../packages/chem_compute_core/tests/test_md_profile_handoff.py)
  takes a single `md_analysis_interface` receipt in `handoff.md_analysis.result`.
  Supply paths, topology, sampling reference, temperature, ordered symbols and
  unique particle IDs plus the original zero-based surface, carbon and nitrogen
  indices. Equal time spacing and complete equal blocks are required. Request
  every retained snapshot for representative selection. For matrix snapshots
  the row vectors in `cell_nm` define the instantaneous area and normal
  (a cross b), with height equal to volume divided by area. Use the checked
  periodic images in `whole_xyz_nm` for export. The selected frame retains
  topology and segment metadata under `md_source.selected_frame`. Map
  particle IDs in topology order. Atom serials are separate identifiers.
  Older length-only snapshots assume a Cartesian orthorhombic cell.
  Density-only inputs
  lack an independent coordinate check. Do not combine replicas as frames.
  For a whole-molecule shell set `shell_seed` to the requested replica
  and match `center` and `cutoff_angstrom` to the upstream shell. Keep all
  snapshots and the molecule partition. The bridge checks residence events,
  censoring and the modal frame against coordinates before rendering. Use
  the returned particle order for constraints. A modal frame represents
  one replica and carries no ensemble convergence claim.
  For open kinetics supply `local_activity` explicitly. The ideal dilute model
  assumes one selected marker per molecule of the mapped reservoir, within
  one exact surface-normal bin in nm. Declare the identity evidence, reference state,
  concentration standard, applicability and maximum block concentration.
  The output uses the mean profile. Paired delete-one-block errors require
  an independence reference, at least three blocks and two occupied blocks
  per marker. These screening thresholds do not establish independence.
  Selectivity is a molar share of listed nonnegative net product fluxes
  at the requested time. Uncertainties cover sampling only.
  For a nonideal 1 M solution, choose `model=constant_activity_coefficient`
  and supply a `gamma`, `range_mol_L` and `evidence` for each C/N marker in
  `activity_coefficients`. Each activity is gamma times concentration divided
  by the standard concentration. Frame or block concentrations must lie within
  the declared range for the fitted coefficient to apply.
* The [condition examples](../packages/chem_compute_core/tests/test_kinetic_conditions.py)
  show how to supply `che` to an open network. Use explicit unit-activity
  proton and electron reservoirs with baseline energies and a transfer
  coefficient for each exchange step. The linear free-energy model changes
  both barriers consistently with the reservoir shift. Each temperature
  needs its own matched state and barrier data. This does not establish
  constant-potential electronic response. A charge-transfer step cannot
  substitute a fixed-charge NEB barrier for this model.
  `molecular_thermal` accepts one nondegenerate minimum in a verified
  molecular reaction report. Supply its aligned electronic energy in eV,
  source hash and explicit alignment reference. The caller establishes
  the mapping of the molecular method and energy zero to the network.
  For fixed reservoirs use `steady_review` with distinct initial coverages
  and a coverage tolerance. The midpoint and endpoint checks can reveal
  unresolved drift or distinct stationary candidates. They cannot prove
  uniqueness. Optional `product` and `step_ev` request a central difference
  of log production rate under a shared shift of both barriers.
  Use one task per condition in `bridge_batch`. Declare the calibrated
  `potential_range_v` and `ph_range` in `che` to block extrapolation on the
  target scale. Without ranges the model has no calibration check.
  With constant-potential grand free energies, supply `potential_response`
  using `linear_grand_free_energy_interpolation`. Provide the potential scale,
  a shared temperature, method and standard state, and ordered energy points
  for every surface species and transition state. Include the reference
  potential as a grid point and match its energies and barriers to the input
  network. The grid covers the requested potential and excludes concurrent CHE
  or NEB barrier corrections.
  A step's `coverage_barrier` can describe a linear transition-state shift.
  Supply matched `reference_amount_per_site` and `slope_ev_per_amount` dictionaries
  for participating surface species and cite the fitted evidence. Both directions
  receive the same shift, preserving their ratio at fixed state energies. The
  rate output includes the endpoint-adjusted barriers and rate constants.
  For competing channels list the desired `products` in `steady_review`.
  Supply `barrier_covariance_ev2` in step order together with the rate-control
  product and perturbation. First-order standard deviations propagate
  transition-state uncertainty with fixed state energies and activities.
  Distinct parallel channels need separate connectivity evidence.
  Batch items may list upstream task IDs in `depends_on`. This orders
  evaluation and invalidates downstream cached results when inputs or
  outputs change. For an open network, `md_from_task_id` references a passing
  `md_interface` dependency and supplies the parent's `md_analysis`. A child
  `periodic_state` uses the parent's static selection and may consume the
  parent's `vasp_result`. Specify a single assessment. Missing or blocked
  dependencies prevent dependent evaluation.
  Regenerate pre-v4 snapshots from full inputs. Persistent reuse requires
  the same local POSIX account, project root and private evidence directory.
  Distinct people sharing one account need separate private workspaces.
  Removing a sample changes the new snapshot and blocks its dependents.
  Earlier snapshots remain historical records.
* For `molecular.cycles.v1` supply `case_id` beside `molecular` or inside
  `molecular_thermal`. The signed closure terms must conserve species and
  reproduce the reported energy residual. A reverse closure term without
  a saddle adds no kinetic channel. Use an uncorrected electronic energy
  for thermal alignment. The response itemizes the correction in eV.
  NEB endpoint TST receipts are checked in both directions. The returned
  mode and downhill evidence keeps the upstream qualification limits.
* For streaming density set `md_analysis.stream_request` to the original
  density arguments and supply `result`, `sampling_ref` and `temperature_k`.
  Keep topology and trajectory files available for identity checks. Use
  complete blocks without pending bytes. A final summary alone supplies
  conservative per-marker block bounds, without coordinates or covariance.
  For an immutable sequence of equal-duration segments, save the density
  `resume_state` after each complete block. Pass the first N-1 states in
  `md_analysis.block_prefixes` in order (for replicas, keyed by seed string).
  The last state comes from the result. Missing intermediate states,
  mismatched file prefixes, timing or second moments invalidate the trace.
  For one run supply `local_activity.independent_blocks_ref` only when
  decorrelation is established. The paired jackknife propagates uncertainty
  through kinetics at mean concentrations. Replicas receive equal weight
  regardless of length. Independent replica evidence is required for
  between-run error estimates. See the [density examples](../packages/chem_compute_core/tests/test_stream_density_bridge.py).
  Compare directional and net fluxes in inverse seconds per reference site.
  Near cancellation the steady review withholds selectivity and rate control
  below the larger of the supplied residual tolerance and a roundoff estimate.
* For [time-resolved local exposure](../packages/chem_compute_core/tests/test_joint_exposure.py)
  add `local_activity.exposure` with surface `site_particle_ids`, `radius_nm`,
  `boundaries_ps`, `interpolation=left_hold` and `sampling_ref`. Use complete
  snapshots, the explicit ideal-dilute `solution-1M` standard, and a horizon
  equal to the observed span in seconds. Boundaries must occur in every run.
  Each particle anchors a periodic cylinder with the selected normal bin
  relative to that atom. Sites are separate conditional predictions.
  Concentrations from the same frame drive the next interval. Coverages
  continue across windows. Window fluxes are integrated extents divided
  by duration. Selectivity uses the ratio of mean net product yields.
  Unit-activity reaction times and correlation diagnostics cannot establish
  steady state or resolve dynamics faster than sampling.
  For correlated replicas supply `groups` partitioning the seeds, with
  `independent_groups_ref` only when supported. Omit the replica independence
  assertion in this mode. Each group has equal weight. Standard errors
  require three independent groups and two occupied groups per marker.
* For [multiple trajectories](../packages/chem_compute_core/tests/test_md_replica_handoff.py)
  pass the complete MD result with replicas and ensemble. Supply
  `replica_paths` in run order when snapshots omit source paths.
  Mean profiles and joint contact probabilities give each run equal weight.
  Tied modes choose the first observed composition in input order.
  Include `independent_replicas_ref` for between-run errors. Independent
  seeds alone cannot establish independence. With three or more such runs
  and two occupied runs per marker, paired delete-one-run estimates replace
  block resampling. These errors hold geometry and energies fixed.
* The [periodic example](../packages/chem_compute_core/tests/test_campaign_periodic_handoff.py)
  supplies `vasp` settings to render the selected geometry in memory.
  Flags follow trajectory order. Use the returned particle order in the
  rendered files. Attach the original frame reference and observed POSCAR,
  INCAR, KPOINTS and POTCAR hashes to static assessments or AIMD summaries.
  A matched AIMD observation reports trajectory length and temperature only.
  For one mapped adsorbate omit its network `g_ev` and provide
  `periodic_state` with its static assessment, reference energy, atom IDs,
  thermochemical corrections and signed reference coefficients. Other
  states and barriers remain explicit. `yield_per_site` integrates signed
  net reservoir production over the chosen interval. Optional
  `sensitivity_ev` maps transition-state IDs to central difference half
  steps. Both barriers change together at fixed reaction free energy.
  Check sensitivity to step size before interpreting a derivative.
* Use full MD detail for structural transfer. A growing density summary
  lacks the original frames and paired block values. `shell_radius_angstrom`
  exports a separate POSCAR containing the surface and each complete molecule
  with any atom inside the cutoff. Supply a full molecule partition. The
  periodic calculation uses the original full frame. Unique frame counts
  compare coordinates and cell rounded to nine decimals in nm, preserving
  repeated visits for statistics. The positive-lag autocorrelation estimate
  is diagnostic. Constant and short traces have no effective sample estimate.
* In open networks `sample_times_s` adds dense BDF output. The last two
  sampled residuals define the window check. Verify basin and time sensitivity
  separately. For a closed unimolecular calculation provide `molecular`
  (a complete molecular.reaction.v1 receipt), `initial` fractions and `time_s`.
  The bridge checks the upstream standard-state shifts, ensemble energies,
  IRC endpoints and both kJ/mol barriers before applying Eyring kinetics.
* For [local text outputs](../packages/chem_compute_core/tests/test_external_handoff.py)
  give `output_files` keyed by export name. Include absolute file path,
  SHA-256, fragment digest and exit code. Only single energy summaries,
  a single metal-unit LAMMPS thermo section, or the generated PLUMED
  distance series are supported. No observation becomes a Gibbs correction.
* In `chem_compute_campaign_evidence_matrix`, optional `efficiency.workflows`
  lists IDs, currencies and ordered stage system IDs. Include explicit
  attempt fees and times. Verified replacements use the stage as demand ID.
  Incomplete workflows retain observed partial costs without a final total.

## Method profiles

A method profile is a versioned scientific configuration. It must include:

- profile ID
- engine family
- task type
- intended use
- input assumptions
- software assumptions
- parameters
- convergence criteria
- validator gates
- known limitations
- recommended citations or documentation sources
- owner/reviewer

### Electrochemical reservoir convention v2

The versioned condition-shift profile is
`docs/method_profiles/electrochemical_ideal_reservoir_v2.yaml`, implemented by
`chem_compute_core.electrochemistry`. It is independent of element, species,
reaction network and engine. The electronic-state method profile remains a
separate authority: choosing a reservoir convention does not qualify energies.

With positive consumed counts and products-minus-reactants energies, reservoir
subtraction gives `+n_e delta_U_SHE + n_H kBT ln(10) delta_pH`. Both target and
baseline voltages must declare their scale independently. Convert each RHE
voltage using its own pH and the shared temperature:
`U_SHE = U_RHE - kBT ln(10) pH / e`. Equal H+/e- counts then have no explicit pH
dependence at fixed RHE voltage; unequal counts retain the residual. Zero counts
add no potential/pH dependence. References are opaque provenance IDs; their
names cannot supply a missing scale. State energies and correction terms must
already represent the declared baseline reservoirs and must count those terms
exactly once. This API does not construct an absolute electron/proton reference.

Condition-shift-only reaction labels and dataset rows use v2 with a hash-bound
`reservoir_convention`. ML policy must declare the exact same convention, so
raw potential features cannot silently mix reference scales. The old v1
`-n_e delta_U` formula is known to reverse the consumed-electron response. It is
retained solely for explicit historical reproduction using
`allow_legacy_v1_replay=True`; its original inputs, values and hashes remain
unchanged. Normal label derivation and default ML freezing refuse unversioned
legacy inputs/rows. Legacy policy and v2 convention cannot be selected together.

Historical label objects remain readable. A historical frozen dataset/model is
not v2 evidence: explicitly review the baseline reservoirs, derive new v2
labels, freeze a new dataset and revalidate downstream models/ranking before
scientific reuse. Never relabel a v1 row, overwrite old CSV/model artifacts or
silently reinterpret an old snapshot. Old snapshots without a convention can be
inspected, but re-freezing/consumption requires an explicit historical replay
policy or a new v2 dataset; changed policy invalidates old snapshot bindings.
This is arithmetic/reference consistency at an engineering ceiling, not project
scientific qualification or execution authorization.

### Explicit reaction bookkeeping and v3 labels

`docs/method_profiles/reaction_bookkeeping_v1.yaml` defines explicit element and
charge accounting in core. It preserves state identity and supplied signed
coefficients, checks each elemental residual and the total charge separately,
and never balances a reaction automatically. Canonical element symbols are
validated using the existing optional pymatgen dependency. Composition and
charge are reviewed declarations; file comments cannot establish these facts.

Selecting `ElectrochemicalReactionRequest.reaction_bookkeeping` produces v3.
Each state declaration must bind its structure identity and review gate.
Reservoir species carry signed coefficients, composition, charge, chemical
potential in eV per species, source and reference-state refs. Their references
must be covered by the reaction. Electron/proton roles require the physical
particle composition/charge and exact agreement with consumed counts.
All reservoir energies bind the exact baseline temperature, pH, voltage, scale
and reference refs. The caller must declare
`explicit_reservoirs_excluded_from_state_and_edge_energies`; v3 adds
`sum(nu_reservoir * mu_baseline)` separately, then the existing v2 condition
shifts. Fixed reservoirs retain their supplied chemical potentials.

The v3 result includes balance residuals, a gate and a separate baseline energy.
ML requires an explicit `reaction_bookkeeping_policy` matching the contract,
method and absolute balance tolerance (positive and at most 1e-8), reservoir
energy sources in dataset `source_refs`, and full evidence coverage. Freeze,
restore and append recompute these results and the target; a new digest alone
cannot legitimize inconsistent declarations. Bookkeeping outputs cannot be
training features. v1/v2 inputs omit the new fields from their derivation hash,
and their labels/rows retain original serialization and arithmetic. Mixed
versions are rejected under a bookkeeping policy; no stored data/model migrates.

This checks mathematical conservation and declaration consistency. It does not
authenticate the declared composition, charge or chemical potentials, discover
duplicate physics inside opaque corrections, propagate uncertainty, or grant
scientific qualification. Those remain independent acceptance requirements.

### Energy correction coverage and v4 labels

The explicit profile `docs/method_profiles/energy_correction_accounting_v1.yaml`
adds a physical coverage check before summation. Every supplied state total
energy and every state/edge correction must have one source-bound coverage
binding, including zero-valued contributions. Each binding names its input
kind, state/reaction ref, zero-based correction index (absent for state energy),
evidence source, review and all atomic physical components it contains.
Components are keyed by `(subject_ref, component_ref)` in a caller-reviewed
common vocabulary. Aggregate corrections must enumerate their constituent
components; names such as `thermal` cannot establish coverage automatically.

State contributions cover their own state. Edge corrections may cover a
supplied state differential or a reaction component. Repeated physical keys
are rejected across layers; matching component refs on distinct states are
allowed. The adapter reserves explicit baseline reservoir components and the
electron/proton condition shifts, including zero shifts/counts. Manual coverage
cannot reuse those automatic component refs under any subject. The checker
does not delete terms, rebalance a reaction or change the energy formula.

Selecting `ElectrochemicalReactionRequest.correction_accounting` requires
explicit reaction bookkeeping and produces v4. ML requires a matching
`correction_accounting_policy`, replays physical coverage and the result before
accepting the target, and requires review evidence coverage. CSV freeze,
snapshot restoration and append use the same checks; rehashing an inconsistent
row cannot bypass them. New fields are omitted for v1-v3, preserving their
complete label/row serialization and hashes. A v4 policy rejects older rows;
no existing data/model is silently upgraded.

The check establishes consistency of declared physical coverage. It cannot
discover hidden components, authenticate a review, or recognize two aliases
deliberately assigned to the same physics. These require independent method
and source review. Uncertainty propagation and real scientific validation
remain separate acceptance requirements.

### First-order uncertainty and v5 labels

The explicit profile `docs/method_profiles/linear_uncertainty_v1.yaml` carries
source-bound standard uncertainty into v5 reaction labels. Every supplied
state energy/correction, reaction correction, baseline reservoir energy and
target/reference potential, pH and temperature condition must be declared as
estimated, explicitly exact, or unknown, with exact source and unit. Unknown is
not zero: the engineering label has no numeric combined uncertainty and a
blocking gate; ML freeze/restore/append reject it.

Estimated inputs express signed response to named standardized latent sources.
The caller declares distinct source refs mutually uncorrelated with unit
variance; a shared ref represents shared uncertainty. The implementation first
sums each source's signed `dG/dx * loading` response across the reaction, then
combines source responses in quadrature. This preserves exact common-error
cancellation and reinforcement. It never assumes independence between two
inputs that share a ref and never infers a distribution from omission.

The supported Jacobian analytically differentiates the current CHE condition
shift with respect to potential, pH, and temperature, and uses reaction
coefficients for supplied state/correction and reservoir energy uncertainties.
It preserves the nominal reaction-energy arithmetic. Selecting `uncertainty`
requires the v4 coverage declaration and five explicit condition source refs;
it produces v5 with a matching ML `uncertainty_policy`. The uncertainty result
is provenance metadata, not a training feature. Older v1-v4 fields and hashes
remain unchanged when uncertainty is not selected.

This is first-order standard uncertainty only, not a calibrated confidence
interval. Source estimates, covariance basis, exact declarations and reviews
are not authenticated. The formula holds supplied state/thermal/reservoir mean
energies fixed against condition changes; it does not estimate DFT errors,
model temperature dependence of those energies, handle nonlinear distributions,
or validate a real scientific result. Cross-program free-energy/statistical
claims still require independent review.

## Scientific decision admission

`chem_compute_campaign.scientific_decision.v1` is the campaign-owned contract between selected workflow scoring and ResearchDecisionPackage compilation.

- Callers must provide explicit `MethodDecisionModel`, `ModelingDecisionModel`, and `ParameterDecisionSetModel` objects.
- Selected and rejected method profiles must use numeric `.vN` versions.
- Decision admission must bind the selected workflow, method profile, model assumptions, parameter domain/values, and source records before creating the aggregate decision.
- The selector must not choose the first candidate method, hard-code parameter values, synthesize evidence, or create rule/default parameter-source records.
- Missing parameter authority, unresolved modeling choices, or explicit approval requirements block real execution and final-input compilation.
- Copied Pydantic objects must be reconstructed and revalidated at decision and package-compilation trust boundaries.

This contract is local decision-admission evidence only. It does not approve a final input, compile the evidence/recovery-complete executable TaskGraph mainline, authorize execution, validate science, release a claim, or promote a capability.

## Evidence-bound TaskGraph admission

Before executable planning, `ResearchDecisionPackageModel` must be bound to explicit source routes, captured decision sources, evidence packages and records, recovery refs, provenance refs, and a canonical evidence-binding digest. Only this evidence-bound form may enter `chem_compute_campaign.research_decision_task_graph.v2`, which retains each scientific decision's authority ref, version, and content digest.

An unbound package, copied or tampered package, raw `CampaignSpec`, or handwritten domain-node mapping must fail closed. The resulting typed TaskGraph retains complete decision, evidence, recovery, and provenance refs on every node, marks only the engine task plan executable, and remains neither final-input approval nor execution approval.

## Structure and molecule normalization

Before compute planning, structures must be normalized with explicit records for:

- atom identity
- coordinates
- cell/periodicity
- charge
- spin multiplicity
- conformer/protomer state
- atom mapping where applicable
- source artifact
- transformation history

## Calculation families

The Research OS must support these families through plugins:

```text
quantum_periodic      VASP and future periodic engines
quantum_molecular     Gaussian and future molecular quantum engines
molecular_dynamics    MD engines
machine_learning      training/inference/active-learning engines
literature            source ingestion and evidence extraction
knowledge             memory, claims, hypotheses, retrieval
```

## Cross-engine scientific flow

A campaign may compose engines, for example:

```text
hypothesis -> literature evidence -> candidate generation -> cheap screening
-> quantum calculation -> MD stability/sampling -> ML model update
-> uncertainty-driven next candidates -> claim review
```

This is an architecture pattern, not a fixed phase plan. The DAG planner decides the concrete workflow from the campaign spec and route policy.

## Scientific validation gates

Gates must be explicit for:

- input validity
- method applicability
- convergence
- numerical sanity
- physical sanity
- reproducibility
- source quality
- claim support

## Redesign control

Follow the [research and reuse policy](23_OPEN_SOURCE_REUSE_POLICY.md). Identify the observable, units, assumptions, applicable software version and source for each changed scientific decision. Compare a representative case and a counterexample with an independent reference where possible. Explain remaining uncertainty.

Update affected method profiles, validation gates and regression tests together. Document changes to defaults and cross-engine contracts where those choices are defined. For MCP changes, verify the corresponding Skill through the [public interface](../CONTRIBUTING.md#mcp-与-skill-同步验收). Keep development evidence in the existing change, without updating archived execution records.
