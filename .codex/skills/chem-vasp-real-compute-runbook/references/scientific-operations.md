## BoltzWann open-circuit electronic transport

Start from the `boltzwann_tables` example in the [VASP runbook](../SKILL.md). Bind the log, conductivity, Seebeck and heat-current tables from the same run by SHA-256. The native chemical potential uses the Wannier Hamiltonian energy zero. Every accepted companion must contain the same native (chemical potential, temperature) coordinates. The constant relaxation time is reported in fs. The supplied tensors already include its effect.

Add the following `transport_analysis` to the sample and set `analysis_batch.detail=false` for a bounded CSV of Cartesian projections. Omit `direction` and use JSON to retrieve the derived tensors. Bounds are inclusive, and the exporter uses only native grid points. Use `next_offset` with the same input digests and options to continue. Keep the returned source digests, axes, unit direction and energy reference alongside the CSV. Optional `lattice_thermal_conductivity` accepts a hash-bound phono3py aggregate summary in `W/m/K` at exact temperatures. For a native tensor use `lattice_phono3py` with its HDF5 source digest, `material_id`, declared `W/m/K` unit and an optional proper rotation from phonon to electronic Cartesian axes. The electronic source digest must match the BoltzWann log. A two-dimensional electronic run preserves its electron-only quantities but blocks total ZT because volumetric lattice normalization is unverified. `carrier_reference` accepts hash-bound DOS-derived carrier type and concentration in `cm^-3` at exact `(μ,T)` points. `carrier_dos` can derive that reference from a hash-bound CSV with `energy_ev,density_states_per_ev`, an explicit cell volume, spin degeneracy and target temperature/doping rows. The resulting μ is relative to the DOS Fermi level and is linearly interpolated only within a same-carrier-type bracket. Total ZT is emitted only with a directional electronic κ, a matching lattice κ and a positive denominator. Otherwise the row keeps its electronic quantities and records the missing condition.

DOS values are states per eV per declared cell before applying `spin_degeneracy`. The inversion uses the change in integrated occupation relative to the supplied Fermi level at each temperature. Its concentrations are net added or removed carriers, with zero for intrinsic. Use `concentrations_cm3` or `concentration_scan` with `start_cm3`, `stop_cm3`, `count` and `spacing` in place of a single `concentration_cm3`. Targets beyond the supplied energy support appear under `issues.carrier_dos_targets`. Extend the DOS coverage and check its sampling before retrying them.

Set `coordinate_mode=carrier_targets` to evaluate the matched transport at the inverted μ values. The default uses exact matches. With `transport_mu_interpolation=linear`, the electronic tensors are interpolated within a bracket at the same temperature before directional evaluation. Check mesh convergence independently. The DOS Fermi coordinate in the transport reference is `offset_to_wannier_ev`. It defaults to the reported BoltzTraP2 Fermi energy for a native `.btj` and zero for the existing BoltzWann convention. Set a verified offset whenever the energy origins differ. For BoltzTraP2, pass the phono3py `primitive_cell` receipt from the native thermal conductivity readback. The recorded primitive volume must match the electronic output cell within the supplied absolute tolerance. BoltzWann can perform the same volume check when `electronic_volume_angstrom3` is supplied. Compare the material and basis provenance separately.

```json
{"direction":[2,-1,0],"temperature_window_k":[300,400],"offset":0,"limit":100,"encoding":"csv"}
```

BoltzWann writes conductivity σ in S/m, Seebeck S in V/K and the heat-current coefficient K in W/(m K). With the reciprocal heat coupling and J = 0, the power-factor tensor is P = SᵀσS in W/(m K²) and electronic thermal conductivity is κₑ = K − TP. These products apply when σ and σS are symmetric to the precision of the native output. A directional value is uᵀPu or uᵀκₑu for unit vector u. This is a tensor projection under the stated constitutive law. Sample geometry, transverse boundary conditions and contacts require a separate model. A 2D run uses the block in its printed periodic plane and the native volumetric units, including the cell-height convention. [Wannier90 BoltzWann manual](https://wannier90.readthedocs.io/en/latest/user_guide/postw90/boltzwann/) · [Wannier90 3.1.0 implementation](https://github.com/wannier-developers/wannier90/blob/v3.1.0/src/postw90/boltzwann.F90)
BoltzWann writes conductivity σ in S/m, Seebeck S in V/K and the heat-current coefficient K in W/(m K). With the reciprocal heat coupling and J = 0, the power-factor tensor is P = SᵀσS in W/(m K²) and electronic thermal conductivity is κₑ = K − TP. These products apply when σ and σS are symmetric to the precision of the native output. A directional value is uᵀPu or uᵀκₑu for unit vector u. Antisymmetric Hall terms are reported in the raw tensor and block reciprocal reductions until the stated symmetry is met. If the log omits τ, the tables and open-circuit reduction remain readable with `relaxation_time_reason=boltzwann_relaxation_time_missing`, while any absolute τ-scaled comparison remains unqualified. A 2D run uses the block in its printed periodic plane and the native volumetric units, including the cell-height convention. [Wannier90 BoltzWann manual](https://wannier90.readthedocs.io/en/latest/user_guide/postw90/boltzwann/) · [Wannier90 3.1.0 implementation](https://github.com/wannier-developers/wannier90/blob/v3.1.0/src/postw90/boltzwann.F90)

For optical response rows, `optical_constants` accepts `model=bulk` or `model=sheet` and a Cartesian `surface_normal`. Bulk `refractive_index`, `extinction_coefficient`, `reflectance` and `absorption_cm_inverse` are reported only for a transverse principal polarization of the symmetric complex dielectric tensor. Sheet conductivity is returned in S after multiplying the tensor response by the XML cell height along `vacuum_axis_1based`. Interpolate the dielectric tensor before integrating a requested photon window. Dataset CSV exports keep native ε rows and put derived constants on their actual interpolated `energy_ev` grid, with `optical_constants_grid` quality evidence when the grids differ. Metallic static limits, non-principal polarization, missing cell geometry and BSE/IP spin mismatches or unverified spin settings remain explicit issues. The response is an optical-spectrum readback and does not establish GW/BSE convergence or a bound exciton without the corresponding evidence.

Inspect `conductivity_dissipation` even without a requested page. The symmetric part controls dissipated power, and a negative eigenvalue beyond the relative printed-precision tolerance flags an indefinite row. Small negative values within that tolerance and singular or unresolved rows have separate statuses. A directional projection from an indefinite or unresolved row is retained only as `raw_directional_conductivity_s_m`, while the normal directional conductivity field stays empty. Native σ and K contain the six symmetric components. A full row-major Cartesian header also preserves independently supplied antisymmetric components. Material antisymmetry in σ or σS leaves the reciprocal reduction unsupported. Check the underlying σ, S and K along with the output precision after a dissipation or reciprocity diagnostic. Recover truncated or mismatched tables, update their hashes and retry the affected sample. A missing heat-current coefficient still permits the power factor if σ and S pass the checks. A lattice thermal conductivity and a compatible geometry are required for total ZT. As-read transport controls and these algebraic checks leave numerical convergence and same-run provenance to independent evidence.

## Candidate Prescreen and VASP Handoff

Keep separate atom-role maps and selective masks for ML preparation, DFT relaxation,
static calculations and local frequency displacements. After reordering, adding an
adsorbate or making a child run, verify the actual mapped atoms rather than freezing
a historical first-N prefix. Inspect the parent catalyst geometry before freezing
it; freezing a migrated metal does not restore its intended coordination. State
whether catalyst metals are substrate or active atoms for this stage.

For an intact-intermediate task, preserve explicit project `scientific_spec` bond,
hydrogen-owner and parent constraints through preparation, submission and acceptance.
The adsorption recipe forwards this same specification into final family acceptance.
Numerical convergence and chemical identity must both hold before advancing to
static/frequency/free-energy use. Keep dissociation as a separately labelled branch.
Use system-specific reviewed contact ranges; VESTA lines and universal distance
cutoffs do not establish chemical bonding. Match the final CONTCAR to the last
complete force block and preserve energy definitions and method/reference pairing.

Collected `CONTCAR` can contain a standard ionic velocity block. The output readers
recognize it while preserving the original bytes; new submission `POSCAR` checks
remain strict. Render a reviewed new input from the structure rather than editing
the original output to make an audit pass. On an older cluster, use the compatible
remote recovery helper and verified parent hashes; never overwrite its source run.

Use `chem_compute_project_structure_screen` when a checked candidate manifest or an adsorption request should be prescreened before VASP. The adsorption route calls the registered VASP candidate generator, then ranks candidates with either `ase_emt` or an explicitly selected local MLIP and returns a stable Top-K plus an in-memory VASP preparation preview. Discover the current schema before calling it; the registered mode is `preview` or `execute_local`. The `local_mlip` option binds a supported model ID, local absolute weight path and SHA-256, and explicit `cpu`, `mps`, or `cuda` device. `CHEM_LOCAL_MLIP_PYTHONS` can register named absolute Python interpreters and compatible model IDs; select `python_environment` when needed, while a single compatible entry can be resolved automatically. Keep a virtual environment's configured `bin/python` path as-is, including its symlink, because resolving it can bypass that environment's `site-packages`. Missing or ambiguous registry matches are reported, and an unregistered setup uses the MCP process interpreter. MCP does not download weights or install packages. MatGL directory weights use a sorted relative-path/content digest, while other supported models use a single checkpoint file; SevenNet also requires an explicit `model_modal`. The receipt includes model/version/weight/device/runtime provenance, eV energy, per-atom eV/Å forces, and force summaries. Optional FIRE or BFGS relaxation requires explicit `fmax_ev_per_angstrom` (0 < value ≤ 0.5) and `max_steps` (1–50), and binds the optimized structure hash into the VASP preview. Set `deduplicate_geometry=true` to cluster equivalent scored or relaxed geometries within their substrate/composition/constraint group before Top-K selection; the receipt records member IDs, representatives, selection reasons, hashes, and the `geometry_match_ltol`, `geometry_match_stol`, and `geometry_match_angle_tol_deg` tolerances.

This is an engineering prescreen only: the manifest issuer is not authenticated, EMT and MLIP scores are not DFT energies, and the operation does not write files, materialize POTCAR, upload inputs, submit jobs, or establish scientific qualification. It does not automatically dispatch the selected candidates or return a ready-to-run prepare request. After reviewing a candidate, create a separate task and explicitly provide its selected `poscar_preview` as `input_bundle_arguments.poscar_content` to `chem_compute_project_prepare`; inspect input/readback verification, then explicitly submit with `chem_compute_project_submit` if appropriate. Attach the candidate identity only when the current prepare schema accepts the complete hash-bound `candidate_source`; do not claim the lineage is bound when it is only present in the screen response.

Before handing an MLIP candidate to VASP, run `vasp_validate_input_set` on the exact input directory. It strictly parses `POSCAR` and reports atom count, element/count order, coordinate mode, Selective Dynamics flags, and any nonempty content after the declared coordinates; malformed structure input returns `invalid`. For adsorption geometry, use the current `structure_adsorption_preflight` or `vasp_compute_task_audit` schema with explicit `adsorbate_indices`, `slab_indices`, and (when checking the frozen mask) `fixed_layer_indices`; provide `adsorbate_bond_pairs` when key bond lengths must be checked. Missing group indices or omitted bond pairs are reported for review rather than inferred. The preflight reports periodic minimum-image distances, x/y boundary continuity, preview-only whole-system in-plane translation, and vacuum above the highest atom. The suggested representation preserves relative geometry and leaves z unchanged; it does not modify the source file.

## Local Modeling Tools

The `vasp` domain catalog also exposes local modeling adapters before a
VASP run is prepared. Discover their exact schemas through
`chem_compute_list_tools` with `server="vasp"`.

Available operations include:

- `vasp_modeling_slab_candidates` for slab, termination, and vacuum candidates;
- `vasp_modeling_adsorption_sites` and `vasp_modeling_adsorbate_candidates` for
  adsorption sites, placement, and bounded coverage enumeration. Candidate requests
  can enumerate `azimuth_angles_deg` around an `orientation_anchor_index`; outputs
  retain each angle and site source. On compatible fcc(111) slabs, `fcc` and `hcp`
  hollows are classified from subsurface registry. Unknown site kinds are rejected
  with a diagnostic rather than treated as an empty result;
- `vasp_modeling_supercell` and `vasp_modeling_defect_candidates` for supercell,
  vacancy, and substitution candidates;
- `vasp_modeling_neb_interpolate` and `vasp_modeling_neb_optimize` for initial
  NEB paths and bounded local optimization;
- `vasp_modeling_geometry_preoptimize`, `vasp_modeling_preoptimize_candidates`,
  and `vasp_modeling_rank_candidates` for local candidate screening;
- `vasp_modeling_phonon_displacements`, `vasp_modeling_phonon_analyze`,
  `vasp_modeling_elastic_strains`, `vasp_modeling_elastic_analyze`, and
  `vasp_modeling_defect_formation_energy` for derived modeling inputs and
  supplied-result analysis;
- `vasp_modeling_pyxtal_candidates`, `vasp_modeling_genetic_search`, and
  `vasp_modeling_reevaluation_render` for structure search and VASP input
  rendering handoff.

These operations return engineering-validation candidates or analysis receipts.
They do not submit VASP jobs and do not establish a scientific result. The
ordinary local modeling adapters do not require persisted research authority.
Inspect current schemas for operation-specific resource and write limits.

### Elastic matrix conventions

- For the [paired six-direction design](workflows.md), set `deformation_convention="cartesian"`
  and `strain_matrices={"paired_cartesian_amplitudes":[0.005]}`. For example,
  positive yz has εyz = εzy = 0.0025. This is a fixed-fractional-coordinate
  deformation; static stresses do not measure internally relaxed moduli.
- For explicit deformations, `vasp_modeling_elastic_strains` takes full 3 × 3 deformation matrices in
  `strain_matrices`. With row lattice A, the default `lattice_left` uses
  `F @ A`. Set `deformation_convention="cartesian"` for `A @ F.T` with
  fixed fractional coordinates. See the [tilted-cell example](../../chem-scientific-modeling/references/workflows.md).
  For a 1% increase in the first lattice vector under the default convention use
  `[[1.01,0,0],[0,1,0],[0,0,1]]`. Check the resulting lattice and a finite,
  positive determinant before running calculations.
- `vasp_modeling_elastic_analyze` takes dimensionless symmetric strain
  tensors in the same field. For the corresponding small uniaxial strain
  in an axis-aligned orthogonal cell use `[[0.01,0,0],[0,0,0],[0,0,0]]`.
  Pair each strain with its symmetric stress in GPa in the same frame and
  order. The strains must span all six independent directions.
- For tilted cells, check the Cartesian deformation from the original and
  final lattices before fitting. Never copy the generation matrices directly
  into the fit. If validation fails, correct the matrix convention or
  missing directions and reuse the matching, verified stresses.

## Remote POTCAR Preparation

For remote VASP preparation, a local licensed `POTCAR` is not always required. If the configured remote VASPKIT profile is available, `chem_compute_project_prepare` can stage the other inputs, generate POTCAR on the remote host, and verify safe element order plus redacted hash/size metadata. `execute=false` only previews; `execute=true` performs preparation and still does not submit. POTCAR contents are not returned or copied to the local machine. This route is currently unavailable to `controlled` execution because its remote POTCAR bundle-binding gate is not implemented; do not describe the controlled path as supported.

## VASPKIT Execution Location

Use local VASPKIT for input preparation and small result sets already on the Mac. Local analysis snapshots and validates its declared inputs, limits their combined size to 32 MiB, and publishes only checked derived outputs. On the patched macOS VASPKIT 1.5.0 binary, task 402 is interactive and runs through the local PTY path with the native `04 -> 402` menu. The local menu writes the independent `POSCAR_FIX.vasp` output. Chem Compute audits its geometry and complete selective-dynamics mask against the source `POSCAR`, while preserving existing fixed directions. When a Mac-prepared input set will be uploaded, task 104 can generate POTCAR from the configured local PBE library; verify element order and POTCAR metadata before staging the bundle.

Use `vaspkit_run_task` with `backend=remote`, `verify_analysis=true`, and the result directory as `workdir` for large cluster outputs. The analysis runs beside those files, retains only validated derived tables there, and returns their summaries and hashes without downloading DOSCAR, PROCAR, or other large inputs. For projected DOS, the local macOS VASPKIT 1.5.0 contract requires `DOSCAR`, `INCAR`, `POSCAR`, and `PROCAR`, and produces `PDOS_ELEMENTS*.dat`. The cluster VASPKIT 1.3.0 route needs `DOSCAR`, `INCAR`, and `POSCAR` and produces `LDOS_ELEMENTS*.dat`; do not apply the local PROCAR requirement to that remote version.

When a child calculation continues on the same cluster, recover `CONTCAR` in the cluster work directory and use remote VASPKIT there when constraints must be regenerated. Reuse the parent POTCAR only after its hash and element mapping match the child input; generate it remotely when that identity does not match. Local tasks with missing configuration, unsupported versions, or unverified outputs must return their concrete blocker and remain on the remote route until validated.

## NEB Extra Gate

For NEB, require these before submit:

- Initial and final structures have the same atom count.
- Initial and final structures have the same element order.
- `IMAGES` matches the declared image count.
- `ISIF` does not allow unintended cell changes.
- `LCLIMB`, `SPRING`, and VTST optimizer settings are explicit or recorded as warnings.
- NEB output parsing never substitutes for NEB input validation.

The registered `vasp_neb_input_consistency_gate` checks the endpoint atom counts and species order. Supply one `IMAGES` integer from 1 through 32, excluding both endpoints. This is the supported Chem Compute path size. Duplicate keys after case normalization, invalid counts and disagreement with `neb_images` block the check. Match the directory sequence to the original input before retrying. Review warnings for non-`ISIF=2`, missing `LCLIMB`, and `IBRION=3` without `IOPT`.

## Monitoring Rule

Report scheduler state directly for an ordinary status request. Use bounded file evidence when diagnosing scientific progress, checkpoint freshness or convergence. For live Slurm step usage, `remote_scheduler` accepts `scheduler_command="sstat"` with one job or step ID and returns per-step AllocCPUS, MaxRSS, AveRSS and AveCPU. Check `usage_status` and `missing_metrics`; unavailable values are not zero and step metrics are not node capacity. Scientific progress diagnosis can use:

- `remote_job_detail` or `remote_slurm_queue`
- `remote_vasp_progress`
- bounded `OUTCAR`, `OSZICAR`, and `vasp.err` summaries

Report statuses as engineering states:

```text
submitted
running
scheduler_completed
collected
parsed
qualified
blocked
failed
```

Do not report `scientifically_successful` unless product evidence and claim gates exist and pass.
