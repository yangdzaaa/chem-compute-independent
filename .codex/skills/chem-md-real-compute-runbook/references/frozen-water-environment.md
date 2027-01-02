# 一个中心水与周围水的冻结相互作用

问的是把**整个周围水簇 B** 从中心水 A 分开，几何保持不变。需要 AB、A、B 各一份同模型的孤立单点；若只有每颗水单独的能量，不能相加代替 B，否则会混入周围水彼此的作用。以下只复核中性单重态、同基组 RHF 的 OpenMM 水簇旧档，不启动电子计算或动力学。

1. 用原轨迹与原选区重放 [水簇抽帧](workflows.md#界面复验和恢复) 的 `md_analysis_interface`。明确给中心氧和原来的邻居选择、电子态与取帧窗口，只抽一个时刻。核对拓扑中的整水分组；固定身份时指定原氧 ID，不按氢键或最近距离重分组。用 `fields=["openmm_binding.status","indexed_snapshots.shell.water_cluster"]`，保留返回的 `result`。若要重建 B 的输入，应按该簇 handoff 的 **neighbors 全部粒子**从本帧切片，保留其原子顺序和周期像，不重选最近邻或重新取像。
2. 用 `chem_compute_campaign_plan_followups` 重放原 `task_family=bridge_batch`，三个 `md_interface` 项各带原 `handoff.output_files.pyscf`（日志、摘要、原片段摘要和退出码），`detail_ids` 列出三项。用本次成功回读的 `details`，不要手填能量。原二聚体 `md_frozen_pair` 不适用于整个多水环境。
3. 用 `chem_compute_call_tool` 调 `local-runtime` 的 `local_run_python_env`，选有 ASE 的登记环境及空工作目录。下段作 `code`，`args` 前两项依次为步骤 1 的精简 result、步骤 2 的 details，均序列化为 JSON 字符串；后三项为 **AB、A、B** 对应的实际 task_id。只传本次重读的数据；脚本不自行读取日志，不能鉴别伪造的回执。

```python
import json
import math
import sys

from ase.units import Hartree, kJ, mol

snapshot, details = map(json.loads, sys.argv[1:3])
roles = sys.argv[3:]
if snapshot["openmm_binding"]["status"] != "verified" or len(set(roles)) != 3 or len(roles) != 3:
    raise ValueError("verified snapshot and three distinct tasks required")
snap, = snapshot["indexed_snapshots"]
cluster = snap["shell"]["water_cluster"]
h = cluster["handoff"]
frame, = h["frames"]
if (cluster["element_source"] != "verified_openmm" or h["length_unit"] != "nm"
        or h["charge"] != 0 or h["spin"] != 0 or h["pbc"] != [False]*3):
    raise ValueError("check isolated neutral singlet water cluster, elements and nm")
ids = frame["particle_ids"]
atoms = {i: [s, [10*x for x in xyz]] for i, s, xyz in
         zip(ids, frame["symbols"], frame["positions"], strict=True)}
waters = [w["particle_ids"] for w in cluster["waters"]]
env = [i for group in waters for i in group]
center = [i for i in ids if i not in env]
if (not waters or len(set(ids)) != len(ids) or sorted(env) != sorted(h["neighbors"])
        or sorted(center + env) != sorted(ids) or h["center"] not in center
        or atoms[h["center"]][0] != "O"
        or any(sorted(atoms[i][0] for i in g) != ["H", "H", "O"] for g in [center]+waters)):
    raise ValueError("incomplete water partition")
energies, logs, models = [], [], []
for key, group in zip(roles, (ids, center, env), strict=True):
    task = details[key]
    if task["status"] != "ok" or task["task_id"] != key:
        raise ValueError(key + ": recheck original task")
    row, = task["required_followups"]
    if (any(row[k] != h[k] for k in ("source", "topology", "length_unit", "charge", "spin", "pbc"))
            or any(row[k] != frame[k] for k in ("step", "time_ps", "joined_frame"))
            or row["selection"] != "exact_frame_time_ps" or row["input_frame_count"] != 1):
        raise ValueError(key + ": frame, source, units or state mismatch")
    frag = row["fragments"]["pyscf"]
    expected = [i for i in ids if i in group]
    if (row["particle_ids"] != expected or frag["unit"] != "Angstrom"
            or frag["charge"] != 0 or frag["spin"] != 0
            or frag["atom"] != [atoms[i] for i in expected]):
        raise ValueError(key + ": frozen partition or coordinates mismatch")
    obs = row["observations"]["pyscf"]
    pin = row["output_files"]["pyscf"]
    if (pin["exit_code"] != 0 or pin["sha256"] != obs["sha256"]
            or pin["fragment_sha256"] != row["fragment_sha256"]["pyscf"]
            or obs["printed_input_check"] != "matched" or obs["source_unit"] != "Ha"
            or not math.isfinite(obs["source_value"])):
        raise ValueError(key + ": unverified PySCF observation")
    logs.append(obs["sha256"])
    models.append(obs["printed_model"])
    energies.append(obs["source_value"])
if (len(set(logs)) != 3 or models[0]["method"] != "RHF" or not models[0]["basis"]
        or any(m != models[0] for m in models)):
    raise ValueError("need distinct logs with the same printed RHF model")
ab, a, b = energies
delta = ab - a - b
print(json.dumps(dict(source=h["source"], step=frame["step"], time_ps=frame["time_ps"],
                      center_ids=center, environment_ids=sorted(env), model=models[0],
                      roles_AB_A_B=roles, log_sha256=logs, energies_Ha=energies,
                      frozen_uncorrected_Ha=delta, frozen_uncorrected_kJ_mol=delta*Hartree*mol/kJ)))
```

仅在退出码为零且有完整输出时读差值。缺项或冲突先回查逐项日志、拓扑和片段来源，不用别帧近似替换。打印方法与基组相同不证明所有数值选项相同，另核对原始计算设置。结果是该构型的裸相互作用电子能，未做基组叠加误差（BSSE）校正，不含结构松弛、外部溶液或熵，不是溶剂化自由能。
