<p align="center"><img src="docs/assets/mark.svg" width="84" alt=""></p>
<h1 align="center">Chem Compute</h1>
<p align="center">A shared workbench for computational chemistry, from molecular structures to cluster jobs.</p>
<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="docs/GETTING_STARTED.md">Get started</a> ·
  <a href="docs/ENGINES.md">Engine support</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

[![Local workbench showing a ball-and-stick model of monolayer MoS₂ with structure controls](docs/assets/workbench.png)](docs/assets/workbench.png)

*The [local web GUI](docs/local-project-workbench.md) displaying the [90-atom MoS₂ example](docs/assets/MoS2.xyz). This geometry illustrates the viewer and has not been relaxed.*

## What can you study?

- **Materials and surfaces.** Build a slab, check VASP inputs and follow the forces on movable atoms. Relate local electronic states to an adsorption site using projected DOS when available.
- **Molecules and reactions.** Search conformers with xTB and CREST, prepare quantum chemistry inputs, then examine Gaussian or ORCA frequencies and reaction paths.
- **Dynamics and interfaces.** Compare density profiles and residence times across trajectories. Estimate free energies from compatible sampling windows and inspect their overlap.
- **Machine learning.** Rank candidate structures with interatomic potentials. Train descriptor models on labelled data and hold out material families to test transferability.
- **Reaction networks.** Compare mean-field microkinetics with spatial lattice kMC under specified activities and site constraints.

The [engine matrix](docs/ENGINES.md) covers VASP and Phonopy, GROMACS and OpenMM, CP2K and Quantum ESPRESSO, and potentials such as MACE and SevenNet. [Choose a workflow](docs/WORKFLOWS.md) and check which steps require an external solver.

## One project, three ways to work

Inspect and edit structures in the browser, script repeatable actions with the CLI, or ask an AI agent to use the Model Context Protocol (MCP). With the same project and task database, you can pick up a job across interfaces. The GUI runs locally without an AI service.

![The GUI, CLI and agents via MCP share files and tasks across local resources and SSH-connected Slurm clusters](docs/assets/architecture.svg)

Use local resources for preparation and small calculations. For configured remote engines, monitor [Slurm jobs](docs/MCP_USAGE.md#中途查看与保存结果) and retrieve outputs. Check numerical convergence in the engine output before interpreting results.

## Quick start

From a checkout with the portable dependencies available in Python 3.12, choose a fresh directory outside the repository. See [first installation](docs/GETTING_STARTED.md) for environment setup. The commands below use a POSIX shell.

```sh
RT="$HOME/ChemCompute/runtime"
python tools/codex_install.py check
python tools/codex_install.py install --install-root "$RT"
python tools/codex_install.py verify --install-root "$RT"
export CHEM_COMPUTE_EVIDENCE_ROOT="$HOME/ChemCompute/evidence"
python -I "$RT/launch.py" --cli workbench open
```

Copy [MoS2.xyz](docs/assets/MoS2.xyz) into a new research folder outside the repository. Add the folder in the workbench and open the file. No cluster access is required. External solvers and model weights are installed separately.

## Documentation and contributions

[Documentation index](docs/README.md) · [Agent and MCP guide](docs/MCP_USAGE.md) · [Architecture](docs/ARCHITECTURE_MAP.md) · [Changelog](CHANGELOG.md)

Most detailed guides are in Chinese. For a bug or method request, [open an issue](https://github.com/yangdzaaa-afk/chem-compute-independent/issues/new/choose) with a small, shareable example. See [Contributing](CONTRIBUTING.md) for reproducing and testing changes.

## Use and citation

[Proprietary internal research software](SECURITY.md). Access and redistribution are subject to authorization. For reproducibility, record the Chem Compute commit and cite the engines, models and datasets you used according to their own terms.
