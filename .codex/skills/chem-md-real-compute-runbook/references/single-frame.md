# 同一帧的势能和力是否一致

仅有 GRO、TOP、TPR 或检查点不能回答能量相差多大。先核对 [OpenMM 末帧与 GROMACS 输入](workflows.md#界面复验和恢复) 的原子顺序、分子重复数、质量、电荷、约束、排除和非键设置。确认两侧实际使用**同一份坐标**：不要把舍入前的检查点和舍入后的 GRO 当作相同输入。比较冻结坐标下的全系统势能和力，不混入动能、约束反力或仅一侧的偏置。

## 已有输出如何只读复核

用 `chem_compute_call_tool` 调 `local-runtime` 的 `local_run_python_env`。选装有 NumPy、OpenMM、MDAnalysis 的登记环境和独立工作目录。下段原样作 `code`，按序给 `args`，使用已授权的绝对路径：

1. 两侧使用的单帧 GRO。
2. 已保存的 [OpenMM State](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.State.html) XML（须含位置、盒、势能、全粒子力，**不是 System XML**）。
3. GROMACS 本次评价的 TPR。
4. 该次 [rerun](https://manual.gromacs.org/2025.2/onlinehelp/gmx-mdrun.html) 已存的单帧 TRR，须含位置、盒、力。使用底层读取器的原生 nm 和 kJ/(mol·nm)，不要套用高层 Å 换算。
5. 同一次 EDR 已提取的 XVG，只有时间 ps、全系统 `Potential` kJ/mol 两列。无表头时须从原命令核实选项；同时间不能证明来源相同。

旧档若已把 `getState` 数值存为 JSON，可用它替换第 2 项，并以第 6 项指定其中记录键。该记录须含 `openmm_kj_mol` 和按原始粒子顺序的 `openmm_forces`（N×3，kJ/(mol·nm)）。若有同帧 `gmx_kj_mol` 和原精度 `gmx_forces`，仅用于交叉检查，不读取预先计算的差值。**旧数值不自带坐标绑定**：用原调用、文件摘要和回执核对输入帧、模型及粒子顺序；无法核实时只报未绑定的数值诊断。

```python
import json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.formats.libmdaxdr import TRRFile
from openmm import XmlSerializer, app, unit

gro, state, tpr, trr, xvg, *key = sys.argv[1:]
g = app.GromacsGroFile(gro)
xyz = g.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
box = np.array([v.value_in_unit(unit.nanometer) for v in g.getPeriodicBoxVectors()])
a = mda.Universe(tpr).atoms
if (g.getNumFrames() != 1 or g.atomNames != list(a.names)
        or g.residueNames != list(a.resnames) or np.linalg.det(box) <= 0):
    raise ValueError("check single GRO, box and ordered TPR names")

def check_frame(x, cell):
    if x.shape != xyz.shape or not np.allclose(cell, box, atol=2e-6, rtol=0):
        raise ValueError("atom count or box differs")
    dx = x - xyz
    images = np.rint(dx @ np.linalg.inv(box))
    error = np.max(np.abs(dx - images @ box))
    if not error <= 2e-6:
        raise ValueError("not the same positions modulo lattice translations")
    return dict(max_abs_nm=float(error), translated_indices=np.flatnonzero(images.any(axis=1)).tolist())

with TRRFile(trr, "r") as reader:
    if len(reader) != 1:
        raise ValueError("expected exactly one TRR frame")
    r = reader.read()
if not (r.hasx and r.hasf):
    raise ValueError("need positions and forces")
gx = check_frame(r.x, r.box)
table = np.loadtxt(xvg, comments=("#", "@"), ndmin=2)
if table.shape != (1, 2) or not np.isfinite(table).all():
    raise ValueError("expected one time, Potential pair")
t, eg = table[0]
if not np.isclose(t, r.time, atol=1e-6, rtol=0):
    raise ValueError("TRR and Potential times differ")
fg = r.f.astype(float)
if key:
    row = json.loads(Path(state).read_text())[key[0]]
    eo, fo = float(row["openmm_kj_mol"]), np.asarray(row["openmm_forces"], float)
    ox = "external frame binding required"
    if ("gmx_kj_mol" in row and abs(row["gmx_kj_mol"] - eg) > 1e-9
            or "gmx_forces" in row and not np.array_equal(row["gmx_forces"], fg)):
        raise ValueError("archived GROMACS record differs")
else:
    s = XmlSerializer.deserialize(Path(state).read_text())
    energy = unit.kilojoule_per_mole
    eo = s.getPotentialEnergy().value_in_unit(energy)
    fo = s.getForces(asNumpy=True).value_in_unit(energy / unit.nanometer)
    ox = check_frame(s.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                     s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
if fo.shape != xyz.shape or fg.shape != xyz.shape or not np.isfinite([eo, eg]).all():
    raise ValueError("check particle count, force shapes and energies")
df = fg - fo
norm = np.linalg.norm(df, axis=1)
i = int(norm.argmax())
print(json.dumps(dict(gmx_time_ps=t, gmx_images=gx, openmm_images=ox,
    openmm_kj_mol=eo, gmx_kj_mol=eg, gmx_minus_openmm_kj_mol=eg-eo,
    component_rms_kj_mol_nm=np.sqrt(np.mean(df**2)), max_atom_norm_kj_mol_nm=norm[i],
    index=i, name=a.names[i], delta_xyz_kj_mol_nm=df[i].tolist()), allow_nan=False))
```

## 如何解释

- 结果统一为 GROMACS 减 OpenMM。力分量 RMS 是全部 3N 个分量差的均方根；`max_atom_norm_kj_mol_nm` 是单颗粒子力差向量的最大模，`index` 为其零基拓扑位置。GRO 显示序号可能被重排，不按显示号、最近邻或元素重新配对。重复同名原子仍须核对源拓扑；State、TRR 本身不能证明身份。
- 只接受相同盒基下逐粒子的整数盒平移，`translated_indices` 列出相对输入 GRO 换像的零基索引。示例容差 2×10⁻⁶ nm 和 10⁻⁶ ps 只用于小盒单精度回读，不是能量或力验收标准。输入有非周期外场、不同坐标系、额外虚位点、帧数或粒子顺序不一致时先查映射，不自动补点、旋转或调参。
- 若差异明显，先查静电远程处理、截断、势移位、色散修正与约束排除。模型改动后的对照要单独标记。单帧相近不证明两引擎等价，也不能据此续接检查点或判断采样收敛。
