# Degree of rate control and selectivity control · 速率控制度与选择性控制度 (DRC / DSC)

See KIN11 for interpretation. Run this synthetic fixture on an empty test project
to save four observations (two temperatures, driven and equilibrium reservoirs).
A, B and C are labelled pools with the same composition; the TS evidence strings
and constant free energies are fixtures, not claims about CO chemistry.

**Fixture:** Run in an empty test project; this creates a synthetic batch.

```json mcp=chem_compute_campaign_plan_followups case=branch-rate-control
{
  "task": {
    "task_family": "bridge_batch",
    "project_id": "test",
    "batch_ref": "branch",
    "source_ref": "synthetic",
    "changes_only": true,
    "items": [
      {
        "task_id": "branch",
        "task_family": "microkinetics",
        "gate_status": "PASS",
        "handoff": {
          "model": "open",
          "pools": {"M": 1},
          "species": {
            "*": {"temperature_k": 300, "reference_state": "synthetic-1bar", "method_profile": "fixture", "unit": "eV", "formula": "", "sites": {"M": 1}, "charge": 0, "g_ev": 0, "evidence": "fixture"},
            "X*": {"temperature_k": 300, "reference_state": "synthetic-1bar", "method_profile": "fixture", "unit": "eV", "formula": "CO", "sites": {"M": 1}, "charge": 0, "g_ev": 0, "evidence": "fixture"},
            "A": {"temperature_k": 300, "reference_state": "synthetic-1bar", "method_profile": "fixture", "unit": "eV", "formula": "CO", "sites": {}, "charge": 0, "g_ev": 0, "evidence": "fixture", "activity": 1},
            "B": {"temperature_k": 300, "reference_state": "synthetic-1bar", "method_profile": "fixture", "unit": "eV", "formula": "CO", "sites": {}, "charge": 0, "g_ev": 0, "evidence": "fixture", "activity": 0},
            "C": {"temperature_k": 300, "reference_state": "synthetic-1bar", "method_profile": "fixture", "unit": "eV", "formula": "CO", "sites": {}, "charge": 0, "g_ev": 0, "evidence": "fixture", "activity": 0}
          },
          "steps": [
            {
              "temperature_k": 300,
              "reference_state": "synthetic-1bar",
              "method_profile": "fixture",
              "unit": "eV",
              "ts": "in",
              "reactants": {"A": 1, "*": 1},
              "products": {"X*": 1},
              "forward_barrier_ev": 0.76,
              "imaginary_modes": 1,
              "connectivity_evidence": "synthetic"
            },
            {
              "temperature_k": 300,
              "reference_state": "synthetic-1bar",
              "method_profile": "fixture",
              "unit": "eV",
              "ts": "outB",
              "reactants": {"X*": 1},
              "products": {"B": 1, "*": 1},
              "forward_barrier_ev": 0.76,
              "imaginary_modes": 1,
              "connectivity_evidence": "synthetic"
            },
            {
              "temperature_k": 300,
              "reference_state": "synthetic-1bar",
              "method_profile": "fixture",
              "unit": "eV",
              "ts": "outC",
              "reactants": {"X*": 1},
              "products": {"C": 1, "*": 1},
              "forward_barrier_ev": 0.76,
              "imaginary_modes": 1,
              "connectivity_evidence": "synthetic"
            }
          ],
          "initial": {"*": 1, "X*": 0},
          "time_s": 20,
          "residual_tolerance_s_inv": 1e-08,
          "condition_sweep": {
            "temperatures": [
              {"temperature_k": 300, "species_g_ev": {"*": 0, "X*": 0, "A": 0, "B": 0, "C": 0}, "forward_barriers_ev": {"in": 0.76, "outB": 0.76, "outC": 0.76}, "evidence": "synthetic"},
              {"temperature_k": 310, "species_g_ev": {"*": 0, "X*": 0, "A": 0, "B": 0, "C": 0}, "forward_barriers_ev": {"in": 0.76, "outB": 0.76, "outC": 0.76}, "evidence": "synthetic"}
            ],
            "reservoir_cases": [{"id": "driven", "activities": {"B": 0, "C": 0}, "evidence": "fixture"}, {"id": "equilibrium", "activities": {"B": 1, "C": 1}, "evidence": "fixture"}]
          },
          "steady_review": {"initials": [{"*": 0, "X*": 1}], "coverage_tolerance": 1e-07, "product": "B", "products": ["B", "C"], "step_ev": 1e-05}
        }
      }
    ]
  }
}
```

## Read a saved control table and plot · 已保存的动力学控制度表图

Replace the token with the returned `snapshot_token`. For your own data
match the batch identifiers and choose a recorded product and TS. Reuse
this task in `visualization_scientific_plot` with `operation:from_kinetic_sweep`
and the same project, a CSV path and `format:csv` to export.

**Recorded:** Use the snapshot token returned by branch-rate-control.

```json mcp=chem_compute_campaign_plan_followups case=recorded-branch-control
{
  "task": {
    "task_family": "bridge_batch",
    "project_id": "test",
    "batch_ref": "branch",
    "source_ref": "synthetic",
    "changes_only": true,
    "since_token": "REPLACE_WITH_SNAPSHOT_TOKEN",
    "snapshot_page": {"inspect": {"task_id": "branch", "kinetic_sweep": {"axis": "temperature_k", "metric": "degree_of_selectivity_control", "species": "B", "transition_state": "outC", "include_plot": true, "include_table": true}}}
  }
}
```

At fixed state energies the dimensionless control is −kBT ∂ln(target)/∂G_TS.
Positive means lowering the TS raises the target locally; negative means
it lowers the target. The symmetric perturbation affects both directions.
The target is net product rate (DRC) or net molar share **within the reviewed
product set** (DSC), not gross formation, electron share or experimental FE.

Under driven conditions let i, b and c be the three rate constants. Then
X* coverage is i/(2i+b+c), B production is b times that coverage, and its share
is b/(b+c). With equal rates the expected controls for B in TS order
(in, outB, outC) are (0.5, 0.75, −0.25) for `degree_of_rate_control` and
(0, 0.5, −0.5) for `degree_of_selectivity_control` at both temperatures.
At equilibrium the net flux vanishes: neither log derivative exists.
These rows stay blank, unlike a resolved zero. Agreement from the two starts
only tests sampled endpoints; it does not prove a unique steady state.
