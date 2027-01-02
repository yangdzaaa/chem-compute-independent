# 一个中心水与周围水的冻结相互作用

问的是把**整个周围水簇 B** 从中心水 A 分开，几何保持不变。需要 AB、A、B 各一份同模型的孤立单点；若只有每颗水单独的能量，不能相加代替 B，否则会混入周围水彼此的作用。以下只复核中性单重态、同基组 RHF 的 OpenMM 水簇旧档，不启动电子计算或动力学。

不知道粒子编号时，先按[从关联回执找回选区](#从关联回执找回选区)执行第 2 步，再做第 1、3 步。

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

## 从关联回执找回选区

不必手抄水氧编号或猜半径。先按原请求重读三份日志（第 2 步）。对于只有这三项、B 至少含两颗水的情况，下段作 `local_run_python_env` 的 `code`，唯一参数为本次 `details` 的 JSON 字符串。由原簇的完整 `neighbors` 和元素表取氧，不从半径内的 `contact_ids` 或 PySCF 局部行号猜全局编号。

```python
import json
import sys

details = json.loads(sys.argv[1])
if len(details) != 3 or any(v["status"] != "ok" for v in details.values()):
    raise ValueError("select three successfully reread tasks")
rows = {}
for key, task in details.items():
    row, = task["required_followups"]
    rows[key] = row
ab, b, a = sorted(rows, key=lambda k: -len(rows[k]["particle_ids"]))
whole = rows[ab]
ids = whole["particle_ids"]
env = whole["neighbors"]
elements = {i: atom[0] for i, atom in zip(ids, whole["fragments"]["pyscf"]["atom"], strict=True)}
if (len(env) < 6 or len(ids) != len(set(ids)) or sorted(env) != sorted(rows[b]["particle_ids"])
        or sorted(env + rows[a]["particle_ids"]) != sorted(ids)
        or len(rows[a]["particle_ids"]) != 3 or whole["center"] not in rows[a]["particle_ids"]
        or elements[whole["center"]] != "O"
        or any(row[k] != whole[k] for row in rows.values()
               for k in ("source", "topology", "step", "time_ps", "joined_frame"))):
    raise ValueError("check frame and center/environment partition")
selection = dict(oxygen_ids=[i for i in env if elements[i] == "O"],
                 charge=whole["charge"], spin=whole["spin"],
                 equilibrated_after_ps=whole["equilibrated_after_ps"])
print(json.dumps(dict(roles_AB_A_B=[ab, a, b], extract=[whole["joined_frame"]],
                      shell=dict(center=whole["center"], radius_nm=whole["cutoff_angstrom"]/10,
                                 water_cluster=selection))))
```

把输出的 `extract`、`shell` 作为第 1 步的参数，`roles_AB_A_B` 依序作第 3 步的后三项。需沿用原分子分析的 `analysis_inputs`，用同一条轨迹对应的 `replicas[].interface_inputs` 更新分段路径与绑定（可由原 OpenMM 任务 `reopen` 回读）。保留原分段顺序、discard_ps、stride 和分子定义；joined_frame 是该窗口中的索引，不是步号。必须再通过第 3 步的来源、时钟、整水与逐原子坐标核对；同一半径不保证同一取像。此法仅恢复指定成员，不证明原来按什么排序选水。

若只有裸轨迹和三份孤立日志，缺少原始交接记录、拓扑、分段时钟或任务绑定，不得从能量、元素或相似坐标倒推粒子身份。先找原 `md_interface` 请求（含输出绑定）及原轨迹分析输入或可重开的父链；不足时只报告已核实的单项。

## 只有整体水簇的一份关联回执

只回查来源时，不必凑齐三份日志。取第 2 步中**整体**任务的单条 `required_followups[0]`（不是裸日志）。即使只剩预览，也可核对几何，但预览没有实算能量。下段作 `local_run_python_env` 的 `code`，第一个参数为该条记录的 JSON 字符串。先用输出的 `replay` 替换同源分子分析输入的抽帧与选壳参数（不叠加旧 `extract`、事件或其他筛选器），保留轨迹、分段时钟、采样窗及拓扑绑定。只读调用第 1 步，再把其精简 `result` 作为第二个参数复核。若原窗口已丢失，勿用同号帧替代。

```python
import json
import sys

row = json.loads(sys.argv[1])
ids, env, center = row["particle_ids"], row["neighbors"], row["center"]
frag = row["fragments"]["pyscf"]
labels = {i: atom[0] for i, atom in zip(ids, frag["atom"], strict=True)}
oxygens = [i for i in env if labels[i] == "O"]
if (row["selection"] != "exact_frame_time_ps" or row["input_frame_count"] != 1
        or row["length_unit"] != "nm" or row["pbc"] != [False]*3 or frag["unit"] != "Angstrom"
        or any(row[k] != frag[k] for k in ("charge", "spin"))
        or len(labels) != len(ids) or not oxygens or len(set(env)) != len(env)
        or center in env or labels[center] != "O"
        or sorted(labels[i] for i in ids if i not in env) != ["H", "H", "O"]
        or sorted(labels[i] for i in env) != sorted(["H", "H", "O"]*len(oxygens))):
    raise ValueError("check whole water cluster, exact frame, units and electronic state")
state = {k: row[k] for k in ("charge", "spin", "equilibrated_after_ps")}
result = dict(source=row["source"], step=row["step"], joined_frame=row["joined_frame"],
              original_selection="unknown", original_hbonds="unknown", scope="geometry only",
              replay=dict(extract_times_ps=[row["time_ps"]],
                          shell=dict(center=center, radius_nm=row["cutoff_angstrom"]/10,
                                     water_cluster=dict(oxygen_ids=oxygens, **state))))
if len(sys.argv) > 2:
    snapshot = json.loads(sys.argv[2])
    snap, = snapshot["indexed_snapshots"]
    cluster = snap["shell"]["water_cluster"]
    h = cluster["handoff"]
    frame, = h["frames"]
    if (snapshot["openmm_binding"]["status"] != "verified"
            or cluster["element_source"] != "verified_openmm"
            or any(h[k] != row[k] for k in ("source", "topology", "center", "neighbors",
                                           "length_unit", "pbc", *state))
            or any(frame[k] != row[k] for k in ("step", "time_ps", "joined_frame", "particle_ids"))
            or [[s, [10*x for x in xyz]] for s, xyz in
                zip(frame["symbols"], frame["positions"], strict=True)] != frag["atom"]):
        raise ValueError("source frame, atom order, periodic image or state mismatch")
    groups = [[i for i in ids if i not in env]] + [w["particle_ids"] for w in cluster["waters"]]
    if (sorted(i for g in groups for i in g) != sorted(ids)
            or any(sorted(labels[i] for i in g) != ["H", "H", "O"] for g in groups)):
        raise ValueError("incomplete water partition")
    result["matched_geometry"] = True
    result["center_water_triples"] = [
        [d, hydrogen, a] for g in groups for d in g if labels[d] == "O"
        for hydrogen in g if labels[hydrogen] == "H"
        for a in (oxygens if d == center else [center])]
print(json.dumps(result))
```

`selection=exact_frame_time_ps` 只说明选时刻。上述重放固定原成员；同帧固定列表和动态最近邻可能给出完全相同的坐标。要证明原选法，需找与该任务关联的原 `shell.water_cluster` 请求，核对 `oxygen_ids` 或 `nearest_oxygen_count`、半径和原帧。周期盒中以中心取像再截为孤立簇；`pbc=false` 不是原轨迹无周期性。若固定列表无法重现原取像，查原选法，不擅自移动原子或认领能量。

`center_water_triples` 仅给中心与环境各水之间的双向 D–H–A 候选。回查原判定还需原分析的 `hbonds` 距离、角度及测试范围；缺失则标记未知。若需另作几何诊断，明确声明新判据，用[双帧水壳](workflows.md#界面复验和恢复)的 `shell.nearest_water` 与顶层 `hbonds.triples`，在原周期盒对齐同一时刻与另一已保存帧；不把该次最近水当作原整簇。单份能量不能证明氢键或分离作用能；需另核日志与打印输入，三项差仍按前文步骤。
