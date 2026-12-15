## Preoptimization Handoff

Choose models by their verified elements, electronic-state support, head/modal and
training purpose. Consensus ranks apply only within one substrate/composition/state
group; model agreement is not calibrated confidence in the target DFT surface.
Preserve a geometric/manual baseline and more than one relevant binding mode when
assessing a new system. Before expanding an expensive DFT batch, use an authorized
representative pilot to measure target-DFT residual forces, identity retention and
cost to the same convergence criterion. Report screening-only work as uncalibrated
when DFT was not requested. Neither an ML force threshold nor a lower initial DFT
force proves an overall speedup or a stable adsorption state.

For local screening, `local_mlip.threads` sets an explicit worker budget. Otherwise
the shared worker honors `CHEM_MLIP_THREADS`, then `OMP_NUM_THREADS`, then its two-thread
default. Check `model_provenance.runtime_resources` for observed Torch threads and
thread environment; multiply each worker budget by actual concurrency. A requested
thread count or CPU utilization alone is not proof of the worker configuration.
Read `force_summaries` for raw and movable-atom maxima; both use per-atom vector norms.
Keep fixed-atom reaction forces separate from the optimizer's active force.

Bind the exact optimized bytes, original atom identities and selected model recipe
into the VASP handoff. Review internal bonds, H ownership, declared stereochemistry,
surface contact and constraints. A missing check remains unknown. Preserve
dissociated or proton-transferred endpoints under their observed identity; exclude
them only from a requested intact-state branch, not from unrelated reaction studies
or valid nonequilibrium training data. Do not force a target identity by silently
freezing its bond. Early identity stopping is used only when requested/configured.
