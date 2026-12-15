# Third-Party Notices

This file records third-party code copied, vendored, or substantially derived into this repository.

Project-owned original code uses the custom Chem Compute Source-Available License 1.0;
scope, historical grants and current compatibility issues are
documented in [LICENSE_SCOPE.md](LICENSE_SCOPE.md). These notices preserve
upstream terms and do not grant permission to relicense third-party code.

## Optional symbolic regression

The separately installed [gplearn 0.4.3](https://pypi.org/project/gplearn/0.4.3/)
package supplies SymbolicRegressor under the BSD 3-Clause license. Its
distribution includes the upstream copyright and license text. Chem Compute
stores numeric program data and evaluates a fixed set of operators.
[TorchSISSO](https://github.com/PaulsonLab/TorchSISSO) was used separately
to check sparse fits. Neither library is vendored here.

## Optional interatomic potential environments

The local transfer adapter calls user-installed [SevenNet](https://github.com/MDIL-SNU/SevenNet)
and [MatterSim](https://github.com/microsoft/mattersim) through their Python APIs.
Both tested package versions carry MIT notices. Their distributions, model
checkpoints and the [mlearn dataset](https://github.com/materialyzeai/mlearn)
are external. No license for model weights or data is granted by this project.

## External LAMMPS solver

The optional [LAMMPS](https://www.lammps.org/) adapter starts the user's
separately installed solver as a standalone process and reads its output
with ASE. No LAMMPS executable, shared library or potential file is bundled.

## Optional OpenMM trajectory reader

Chem Compute uses the separately installed, unmodified [MDTraj](https://github.com/mdtraj/mdtraj)
library through its Python interface for streaming DCD checks. The tested
1.11.2 distribution declares LGPL-2.1-or-later and includes its license.
The application does not vendor MDTraj, OpenMM force-field data or molecular
examples. Runtime preparation uses data from the user's installed [OpenMM](https://openmm.org/).

## Native desktop runtime dependencies

The native desktop uses separately installed PySide6/Qt for Python and VTK,
with NumPy and ASE for scientific arrays and structure conversion. The tested
Windows environment contains PySide6-Essentials 6.11.1 (metadata:
LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only), VTK 9.6.2 (BSD), ASE 3.29.0
(LGPL-2.1-or-later) and NumPy 2.5.1 (its own bundled license notices).
Sources: https://www.qt.io/qt-for-python , https://vtk.org/ ,
https://ase-lib.org/ and https://numpy.org/ .

These are runtime dependencies, not copied application interfaces. The Qt
binding's LGPL option and component-specific terms must be met for a custom
licensed distribution; using the dependency does not automatically relicense
it under Chem Compute's terms. Distributions must retain the applicable full
notices and corresponding-source/relinking information where required. Current
source-snapshot installation reuses an existing Python environment; a complete
frozen Windows scientific application remains a separate packaging task.

The terminal screen model uses unmodified pyte 0.8.2 (LGPLv3),
https://github.com/selectel/pyte , and wcwidth (MIT), https://github.com/jquast/wcwidth .
They are separate replaceable Python dependencies, not copied terminal protocol
code or frozen into the bootstrap. Redistributors must preserve the package
licenses and the LGPL source/replacement rights. The current screen adapter
reuses pyte's parser; it is not a claim of complete xterm protocol support.

The optional standalone Windows bootstrap is built with PyInstaller 6.22.3
(GPL-2.0-or-later with its bootloader distribution exception; some files
Apache-2.0), https://pyinstaller.org/en/stable/license.html . It freezes only
the stdlib launcher with CPython, not Qt/VTK/pyte or the scientific application.
The build includes CPython's full license, PyInstaller's COPYING including
the exception, the project license and these notices beside the executable.
The exception does not alter any bundled dependency's terms. This bootstrap
is unsigned and is not a complete Windows product installer.

The offline Windows distribution builder also copies a private CPython runtime
and the installed dependency closure of the declared base/desktop/visualization
requirements. Its `runtime-build.json` records exact versions, available license
metadata and upstream URLs. Original distribution license files remain inside
each `.dist-info` directory, and the libraries remain separately replaceable.
Only Qt Widgets is used; Qt Quick/QML assets and development-only editable
registrations are omitted. No proprietary solver executable, POTCAR data, model
weights, machine profile or user project is bundled. This is an unsigned
development distribution; building or testing it is not certification that every
dependency's redistribution/source obligations have been independently fulfilled.

## Ester Studio 2.2.3 (adapted numerical modules)

The 17 numerical modules under
`packages/chem_compute_core/src/chem_compute_core/_ester/` were adapted from
Ester Studio 2.2.3. Copyright (c) 2026 Zixuan Zhang. Source:
https://github.com/Ahey1/Ester-Studio/releases/tag/v2.2.3 .
`_ester/SOURCE.json` records upstream module paths, source/integrated hashes
and adaptation details. The full custom upstream license is retained at
`packages/chem_compute_core/src/chem_compute_core/ester_studio_LICENSE.txt`.
No upstream application interface or executable is bundled by this extraction.

This is a source-available custom license, not a GPL license. Its restrictions
must not be omitted or replaced by the project's own license declaration. Changing
the project license does not establish combined-distribution compatibility;
see LICENSE_SCOPE.md. Backend fixes
made after extraction remain changes to derived content under the applicable
upstream terms; the initial hash inventory is not an assertion that current
module contents are unchanged.

## Custodian VASP error signatures (adapted subset)

The read-only VASP error-signature catalog in
`packages/chem_compute_vasp/src/chem_compute_vasp/custodian_vasp_signatures.py`
is adapted from `VaspErrorHandler.error_msgs` in Custodian's
`src/custodian/vasp/handlers.py`. The downloaded source declares version
2026.10.21 and MIT licensing in its `pyproject.toml`; its archive has no Git
metadata, so the source commit could not be verified. Upstream:
https://github.com/materialsproject/custodian . Only selected diagnostic
signatures are reused. Warning-only entries, process control, file mutation,
recovery handlers, and the rest of the Custodian framework are excluded.

The MIT License (MIT)

Copyright (c) 2011-2012 MIT & LBNL

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## 3Dmol.js 2.5.5

The unmodified official browser bundle is distributed under
`apps/research_workbench/vendor/3dmol/`. Source:
https://registry.npmjs.org/3dmol/-/3dmol-2.5.5.tgz ; upstream:
https://github.com/3dmol/3Dmol.js . Copyright (c) 2014, University of
Pittsburgh and contributors. License: BSD-3-Clause, including upstream's
GLmol (MIT option), Three.js and jQuery notices. The complete upstream
`LICENSE` and bundled notice are retained as `LICENSE.txt` and
`3Dmol-min.js.LICENSE.txt`. Declared dependency license references for
pako (MIT AND Zlib), upng-js, iobuffer and netcdfjs (MIT) are retained in
`DEPENDENCY_LICENSES.txt`; their reference versions do not attest to the
exact dependency versions inside the upstream compiled bundle.

`source.json` records the npm archive integrity and individual file hashes.
The report exporter embeds the same viewer and complete retained notices;
the portable payload includes these files. No JavaScript code is copied
into the project's own renderer or modified. User-authorized code reuse:
TASK-0314. The browser runtime requires WebGL; no npm or Python dependency
installation is required for this resource.

Dependencies used through package managers are tracked in `docs/execution/EXTERNAL_DEPENDENCY_REGISTRY.md`. Open-source reuse decisions are tracked in `docs/execution/OSS_REUSE_LEDGER.md`.
