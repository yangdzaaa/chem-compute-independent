"use strict";
// Synthetic sources for the loopback structure and workbench suites.
// Only create a fresh directory. The workbench test edits README.md and water.gjf.
const fs = require("node:fs");
const path = require("node:path");
const root = process.argv[2];
if (!root || !path.isAbsolute(root)) throw new Error("Supply an unused absolute fixture directory");
const cube = path.resolve(__dirname, "../../../packages/chem_compute_gaussian/tests/fixtures/nonorthogonal_origin.cube");
const sources = {
  "README.md": "Isolated local workbench UI fixture\n",
  "water.gjf": "%chk=water.chk\n%mem=1GB\n%nprocshared=1\n#p HF/STO-3G SP\n\nWater\n\n0 1\nO 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043\n\n",
  POSCAR: "silicon\n1.0\n3 0 0\n1 3 0\n0.3 0.2 4\nSi\n2\nSelective dynamics\nDirect\n0 0 0 F F F\n0.5 0.5 0.5 T F T\n",
  "slab.vasp": "surface\n1.0\n5 0 0\n0 5 0\n0 0 16\nCu\n4\nCartesian\n0 0 3\n0 2.5 3\n2.5 0 3\n2.5 2.5 3\n",
  "labelled.extxyz": '2\nLattice="4 0 0 0 4 0 0 0 4" pbc="T T T" Properties=species:S:1:pos:R:3:REF_forces:R:3:tag:I:1 REF_energy=-1\nH 0 0 0 0 0 .1 3\nH 0 0 1 0 0 -.1 7\n',
  "field-associated.extxyz": '2\nLattice="3.2 0.8 0 0.3 2.1 0.3 0 0.6 2.7" Properties=species:S:1:pos:R:3 pbc="F F F"\nO 2.4 -0.8 1.8\nH 2.9 -0.7 1.8\n',
  "nonorthogonal_origin.cube": fs.readFileSync(cube),
  "residues.gro": `Water
    3
    1SOL     OW    1   0.000   0.000   0.000
    1SOL    HW1    2   0.076   0.000   0.050
    1SOL    HW2    3  -0.076   0.000   0.050
   2.00000   2.00000   2.00000
`,
  "ordered.cif": `data_si
_cell_length_a 5.4
_cell_length_b 5.4
_cell_length_c 5.4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Si1 Si 0 0 0 1
Si2 Si 0.25 0.25 0.25 1
`
};
fs.mkdirSync(root, { mode: 0o700 });
for (const [name, data] of Object.entries(sources)) {
  fs.writeFileSync(path.join(root, name), data, { flag: "wx" });
}
