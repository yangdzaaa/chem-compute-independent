---
name: chem-reaction-kinetics
description: Design and execute reaction-kinetics models through Chem Compute, distinguishing spatial kMC, microkinetic ODEs and scientific rate/coverage evidence.
---

# Reaction kinetics: MKM and kMC

## Run and resume spatial kMC through MCP

Discover `chem_compute_campaign_plan_followups` on `compute`. Call it directly with `{"task":{"task_family":"microkinetics","schema":"lattice_kmc"}}` for the current model and option definitions. The example below uses synthetic reversible adsorption on four independent sites. Its gate applies only to this fixture. Use the actual upstream gate and sourced rates for research.

```json mcp=chem_compute_campaign_plan_followups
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
        "seeds": [1,3], "equilibration_s": 0.0, "end_time_s": 5.0
      },
      "options": {"event_budget":1}
    }
  }
}
```

Expect `partial` after one event per replica. Withhold dependent predictions. Copy `required_followups[0].checkpoint` into `task.handoff.checkpoint`, keep the document and seeds unchanged and use `options.event_budget=1000` for the next call on this fixture. On `BLOCK`, inspect `caveats` and recover the matching document and checkpoint. Incompatible versions require a fresh run from the original inputs within the authorized budget. Never edit a digest or version to resume.

After `ok`, check the prediction's `status`, production window, exposure and replica uncertainty. Here `complete` covers only the requested five seconds. Scientific qualification remains `not_evaluated`. A longer stationary window, independent sampling and physically justified rates are needed to infer catalytic performance.

For selectivity supply `handoff.options.selectivity` with named reservoir products, weights, basis and source. Confirm that each reservoir occurs in the network. Only interpret `windows.production.selectivity` on a complete window. Check the chosen gross or net flux definition, denominator, duration and independent replicas.

## Fit and replay kinetic conditions

Discover the fit document by calling `chem_compute_campaign_plan_followups` directly with `{"task":{"task_family":"microkinetics","schema":"fit_kinetics"}}`. The following synthetic example fits one transition-state shift using two transient coverages with specified correlated errors. It uses a 1 bar standard state, a unit reservoir activity and one site per reference site. The supplied observation times are in seconds and the energy inputs are in eV.

```json mcp=fit_kinetics_correlated_adsorption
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
        "settings":{"starts":1,"holdout_intervals":true},
        "output":{"detail":"full","include_checkpoint":true}
      }
    }
  }
}
```

On `partial`, resume using `required_followups[0].checkpoint` as `task.handoff.checkpoint` and a sufficient forward-solve budget for the next call. Keep the document and runtime identity matched. A completed checkpoint can be reopened with a different `output.detail`. On `BLOCK`, inspect `caveats` for invalid or missing input. A changed model, observation or incompatible checkpoint calls for a fresh fit and validation.

For research provide independently sourced holdout groups, a consistent network and energy standard state, each condition's temperature and reservoir activity or pressure standard, and both potential references and pH for CHE. Keep the exact observation order in a symmetric positive definite `observation_correlation` with a unit diagonal. The matrix describes standardized errors in the declared linear or natural-log spaces within a condition. State the TOF denominator and sampling window. Check provenance, `independent_validation`, `sensitivity`, parameter bounds, and `profiles`. A lower objective found in a profile requires reconsidering the main fit before replay. Read pointwise coverage and complete-condition joint checks under `holdout_interval_check` as diagnostics under the declared error model. A training-only example leaves independent validation absent and scientific qualification `not_assessed`.

For forward replay use a `bridge_batch` with the fit as a dependency and the child `fit_from_task` binding the exact fit task, condition and validation error limit. Check the returned condition identity, forward and reverse rates, and site balance. Spatial kMC inference additionally requires a supported site mapping, event rules and a sampling assessment.

For an MD interface handoff, preserve the source selection and time grid. Check `temporal_weighting` when using `occupied_fraction`. If `elapsed_blocks_share_samples` is reported, retain the point estimate and withhold independent error bars. Do not convert exposure to activity without an explicit physical model.

## Method references and other interfaces

The names below refer to other software versions and workbench operations. Use live MCP discovery for callable names.

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-reaction-kinetics`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

Use shared business services and discover current kinetics operations. A model plan or library import is not execution. Use mature numerical solvers with bound network/parameter provenance; do not reimplement an existing solver as a prompt script or wrap a site-custom group script as the product capability.

The implemented mean-field route is described in `repo:docs/microkinetics.md`. Query `microkinetics_schema` through the shared analysis service, execute `microkinetics_run`, and export with `microkinetics_export`. The native research menu provides species, independent site-pool and elementary-step tables, conditions and a reaction graph over this service. The native parameter-scan tab calls `microkinetics_scan` and compares coverage, product flux, selectivity and steady-state residuals at each integration endpoint. Complete scan results can be saved as JSON. `microkinetics_rate_control` is available through the shared analysis service.

For gas-phase unimolecular networks, query `microkinetics_molecular_schema` and call `microkinetics_molecular_run` with complete parameters of independently verified molecular workflows. Bind one unique saddle to each declared pathway, check thermal consistency, the real-mode ZPE, endpoint identity, direction, transmission coefficient and units. Verify the time profile against the [two-state solution and torsion case](references/molecular-tst.md). Treat signed displacement agreement as a check on starting coordinates only. See `repo:docs/microkinetics.md`.

MKM needs explicit species, site occupancy and conservation, elementary forward/reverse steps, rate convention/units, activities, temperature, initial coverage and integration/steady-state tolerances. Include vacancy balance and verify coverage positivity and total sites. Preserve rate constants or transition-state free energies and standard states. For potential dependence state potential reference, sign, electron stoichiometry, transfer coefficient and temperature; do not assume a universal Butler–Volmer direction.

Use `site_capacities` and each species' `site_occupancies` for independent pools and competing occupancy. Fractions are counts per reference site, not necessarily bounded by one; activities divide these by `activity_standard`. Supply complete `species_composition` and/or `species_charges` to check elements/charge. Missing metadata remains unknown. Positive `reduction_electrons` denotes implicit incoming electrons; do not count the same electrons again as explicit reactants. Input chemical identities remain user declarations.

TST steps require supplied standard-state `forward_barrier_ev` and `reaction_free_energy_ev`; forward/reverse share one transition state and use kBT/h. This converts supplied free energies, not raw DFT energies or automatic entropy corrections. Declared ΔG must agree with explicit positive rate ratios; complete ΔG networks also reject inconsistent closed stoichiometric cycles. Barrier/standard-state adequacy still needs independent evidence.

Report time evolution, forward/reverse/net rates, coverage, steady-state residual and TOF normalization. Selectivity requires explicit product definitions and comparable fluxes. Rate-control sensitivity requires paired perturbations of the same transition state with thermodynamic consistency; changing a single rate independently is not automatically a Campbell degree of rate control.

`refine_steady_state` returns a separate constrained local steady root without replacing transient samples. It computes the dynamic stoichiometric matrix's left null space and anchors all linear invariants to the declared initial state, including disconnected reaction families and inert species. Inspect the reported invariant residual, rank cutoff and steady derivative; compatibility does not prove uniqueness or kinetic reachability. Scans independently restart the declared initial state. For SHE/RHE and pH coupling, pass the explicit `electrochemical` convention and reference pH documented in `repo:docs/microkinetics.md`. The solver normalizes both voltage endpoints to SHE and applies 10^-pH to the declared proton reservoir. Use reference-potential rate coefficients at unit activities and verify the origins of any pre-corrected free energies to avoid counting the pH term twice. Temperature scans require TST steps. Paired-TS DRC requires positive selected-product flux and steady residuals at baseline and both perturbations. Check perturbation-size convergence and alternate initial states before interpretation.

Spatial kMC needs lattice/site identities and adjacency, state-dependent event eligibility, diffusion/adsorption/desorption/reaction events, rate units and physical time mapping. Generic well-mixed SSA is not a surface lattice model. Record RNG seed, replicas, equilibration, observation length, finite-size effects and uncertainties. Preserve failed/absorbing states. MD/DFT/MLP-derived barriers need source and method identity; a formal multiscale link does not validate the rates.

Use `lattice_kmc_schema`, `lattice_kmc_run` and `lattice_kmc_export` for the shared rejection-free spatial solver. The model binds explicit sites and undirected edges, one- to three-site event rules, reservoir changes, and rate sources. Supply periodic adjacency explicitly for manual graphs. The solver evaluates local neighbor corrections from current occupations and records coverage, gross event rates, net product TOF, per-site residence and involvement, and independent replica uncertainty. The site-normalized flux and positive net product selectivity use the declared reservoir stoichiometry. Review the graph and each rate source before interpreting reaction hotspots or estimates of catalytic performance. The analysis operation and analytic validation are documented in `repo:docs/lattice-kmc.md`.

For three roles specify `motif="open_chain"` (second role central, ends nonadjacent) or `"triangle"`. Check [per-assignment rates and degeneracy](references/kmc-three-site-degeneracy.md), the mapping of inverse roles, spectator counts and the periodic span. Increase slab repeats if a three-edge cycle winds around the cell. Choose `rate_update="local_tree"` to refresh propensities affected by changed occupations, including spectator contributions. Compare counts, residence times and physical time against the default full update. Different floating-point summation orders can change individual trajectories.

For an actual slab use `lattice_kmc_slab_schema` and `lattice_kmc_slab` with a task, file or structure reference. Verify [surface atoms, periodic images and coordination](references/slab-periodic-neighbors.md). Require both in-plane directions to connect. Review each site family separately and retain its source atoms. Use `lattice_kmc_slab_run_schema` for the parameters of `lattice_kmc_run`, supplying `parameters.slab`, top-level `expected_source_sha256` from the preview and kinetic terms in `document`. Bind the preview digest of each larger size in `parameters.larger_slabs`. The native kinetics workspace also supports a single tracer at a supplied uniform rate. Do not infer occupancy, stacking or barriers from geometry.

Use `parameters.table="replicas"` when exporting per-replica window coverage, observed counts and product TOF. The observation window uses occupancy residence times. Standard errors and nominal 95% Student t intervals are based on independent replicas, with pointwise intervals for sampled time traces. An interval requires at least two replicas, positive measured variance and distinct finite limits. Coverage plot error bars show standard errors. Check stationarity, finite-size and rate-model sensitivity separately.

For a finite-size comparison, add up to seven explicit `larger_lattices` to the `lattice_kmc_run` document. Supply each lattice's source, sites, edges and a distinct seed. Keep the joint initial site-type and state fractions fixed, use strictly increasing site counts and check periodic connectivity and preparation across sizes. The top-level plot and replica statistics refer to the base lattice. Inspect `finite_size.cases` or export `parameters.table="finite_size"` for window means, absorbed replica counts and changes from the preceding size. Adjacent differences share one ensemble. Report uncertainty, observation limits and the physical tolerance before drawing conclusions about size convergence. See the periodic-ring reference in `repo:docs/lattice-kmc.md`.

## Searchable method references

- Use the lattice and MKM rate entries when mapping calculated energies to kinetic inputs. [Local kMC detailed balance](references/kmc-local-detailed-balance.md) · [DFT energies and MKM rate constants](references/mkm-dft-to-rate.md)
- Use the sampling entry when choosing observation windows or interpreting event counts. [kMC observation and independent replicas](references/kmc-observation-and-replicas.md)

Use `services_search_import` with `format=scientific_guides` and `source=reaction-kinetics` to index these cards. Query the returned index ID and verify source hashes.

The cards use Chinese prose and Chinese/English search terms. For repeated lookups, reuse the companion VASP Brain SQLite FTS5 scripts. Run the example from the project Skill directory (`.codex/skills`) or from the installed directory containing both Skill folders. Set `/path/to/kinetics.sqlite3` to a writable file in a user-owned directory outside the source tree.

```sh
python vasp-calculation-brain/scripts/build_index.py --input-root chem-reaction-kinetics/references --output /path/to/kinetics.sqlite3
python vasp-calculation-brain/scripts/query_index.py --db /path/to/kinetics.sqlite3 --query "局域 势垒" --workflow lattice_kmc --version chem.compute.lattice-kmc-input.v1 --json
python vasp-calculation-brain/scripts/query_index.py --db /path/to/kinetics.sqlite3 --query "transition state standard state" --workflow mkm --version chem.compute.microkinetics-input.v1 --json
```

Rebuild the small index when updating the cards. The results contain source URLs, card hashes, applicability and the exact input-contract version. Read the linked card in full and check its conditions against the actual network and rate sources.

If a backend is missing, state the precise unimplemented execution stage and continue independent preparation or analysis. Never present this scientific coverage guide as proof that every target engine or kinetics method is already implemented.

## Local scientific references

先按问题查[判断与复算](references/decisions.md)。KIN01–08 建立能垒与速率式，KIN09–16 求稳态、验守恒和辨识参数，KIN17–24 核对晶格事件、相互作用与 kMC 统计。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

先用[知识检索](../chem-knowledge/SKILL.md)核对 `review:R04`、`review:R05`、`review:R22` 与 `paper:K01`。查当前项目可用求解器和输入契约。明确模型假设与已经实际完成的计算。

1. 列出物种、空位、独立位点池、占位数、基元步骤和正逆方向。检查元素、电荷、位点和速率单位。电子或质子储库只计一次。记录活度、标准态、电位标尺、温度和初始覆盖度。
2. 速率由势垒推导时，追溯过渡态和两侧自由能的参照及校正。核对正逆速率之比和闭合回路。热力学平衡检查详细平衡，受驱稳态检查净流和残差。
3. 平均场模型检查覆盖度、独立守恒量、初态与积分窗口敏感性。空间 kMC 记录晶格邻接、事件条件、周期连接、随机种子、独立副本、平衡期、观察时间、尺寸效应和吸收态。
4. 报告通量、TOF 分母、选择性定义和不确定度。速率控制度说明固定变量、成对扰动和步长检验。Tafel 斜率附电位窗口和拟合误差。没有动力学证据时保留竞争解释。
