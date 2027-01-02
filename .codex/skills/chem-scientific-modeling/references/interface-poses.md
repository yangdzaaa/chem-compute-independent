# 曲面和台阶上的局部位姿

先检查原始结构的晶胞、周期方向、层约束和原子顺序。管壁侧面、缺陷边缘或台阶不能直接用全局 z 高度描述。工作区结构候选的 `adsorbate` 操作可选 `height_reference="local_site"`。对于三维周期 POSCAR，可在现有定向吸附 MCP 指定局部法向。非三维周期结构使用下方工作区候选接口。

## 曲面和氧化物台阶 · 局部吸附位姿，配对导出裸态和吸附态

以裸态 POSCAR 为保留的母体，将吸附态写入新目录。此合成例假定 0、1 是桥位两端，2 在相邻阶面，分子沿 +z；三个编号均为**裸态零基行号**，按实际几何替换。检查 `outward_hint` 与局部法向的符号，例如管壁朝 +y 时用 [0,1,0]。不传 `local_frame` 仍沿朝 c 的晶面法向抬高，单改分子 `direction` 不改变结合原子位置。

```json mcp=structure_build_adsorption_sites case=local_facet
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR.bare","adsorbate_path":"/project/OH.xyz","output_dir":"/project/step-pair","placement":{"site_indices":[0,1],"local_frame":{"frame_indices":[0,1,2],"outward_hint":[0,0,1]},"molecule_index":0,"molecule_axis":[0,0,1],"direction":"surface_normal"},"height":2.0}}
```

首个框架原子必须属于结合位点，另两个依次定切向和切平面。用下方 `structure_adsorption_preflight` 对照清单和输出 POSCAR，核对 `directed_site.bare_sha256`、`frame_indices` 和 `atom_identity_map` 的母体、分子来源，不能按元素猜氧原子归属。`directed_site.local_heights` 沿初始局部法向、以当前位点中心为零测结合原子、质心和最低原子高度（Å）。局部模式的高度筛查取该最低值，`height_summary.min_height_above_slab` 仍是全局对照。最短跨组距离、周期镜像及真空需另查。给出完整初末映射时 `motion` 扣除位点平移，但不消除局部表面转动。刚体初猜和几何诊断不等于位点或能量验收。

### 共吸附片段与跨周期接触

例如合成 MgO 台阶沿用上面的晶胞方向与局部桥位。12×16×24 Å 正交裸胞中 Mg 在 (3,5,6)、(5.8,5,6)、(3,2.6,4.2)、(9,5,6)，O 在 (3,5,4)。把两组 OH 当作一个刚体初猜放入上例 XYZ，源顺序为 O(0,0,0)、H(0,0,1.06)、O(4.6,0,0)、H(4.6,0,1.06)。按输出清单 `atom_identity_map` 核对分组后的零基行号，再预检：

```json mcp=structure_adsorption_batch_preflight case=facet_fragments
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"structure_paths":["/project/step-pair/POSCAR.ads_00_bridge"],"candidate_manifest_path":"/project/step-pair/adsorption_candidates.json","adsorbate_bond_pairs":[[5,7],[6,8]],"adsorption":{"fragments":[[5,7],[6,8]],"ranges":{"Mg-Mg":[0.5,1.21],"Mg-O":[0.5,1.21],"O-O":[0.5,1.21],"H-Mg":[0.5,1.21],"H-O":[0.5,1.21],"H-H":[0.5,1.21]}}}}
```

半径比仅为示例。逐组核对 `fragment_contacts`，比较 `fragment_clearance.between` 的片段间周期距离与 `self_image_A` 的自身镜像距离。若第二组 OH 的 x 改为 1.4 或 10.6 Å，两种情况下 O–O 最近距离都为 1.4 Å。`interfragment_bond_candidates` 表示按给定范围出现跨片段连边，要复核摆位、分组和阈值；不是已经成键或发生反应的判据。

若跨胞提示仍在，先以 `xy_centering_policy="off"` 对**原 POSCAR** 调用 `structure_adsorption_preflight`。需另存且已授权时，调用 `structure_convert_with_ase`，令 `input_path` 为该原件、`output_path` 为项目内新文件，输入输出格式均为 `vasp`。`adsorption_periodic_review` 传原零基 `adsorbate_indices` 和该次 `periodic_representation.transform_review`，不手改坐标。工具从原件重建整个晶胞的面内平移，不能仅挪动一个 OH。对副本重复同判据预检，核对新 `source_geometry_sha256` 等于原 `preview_geometry_sha256`，逐项比对接触、键和冻结行。保留原位点编号及两份文件摘要；未通过的仍单列。仅导出结构，不处理 INCAR、外场、固定空间原点或其他依赖绝对坐标的设置，这些须另核。

检查重复种子时，将原件与副本一同交给 `structure_adsorption_batch_preflight`，不传 `reference`，沿用相同的分组和接触判据并指定 `adsorption.symprec_A`。对照 `equivalence.groups` 与 `periodic_copies`（零基行号），只把全胞平移已核实、同组的两项视作同一几何的候选；原件的跨胞提示仍保留。这里不核电子设置、外场或绝对原点，不能自动免算。核优化前后位移时另用实际交给引擎的副本作为参考，不用平移前原件替代，也不要因分组相同而忽略冻结行移动。

## 取向不同的合理构型 · 等价吸附位姿去重与覆盖度

例：在同一 MgO 台阶顶位预筛水分子的转角，不想算一堆等价构型。合成裸态使用 12×16×24 Å 正交胞，Mg 依次在 (3,5,6)、(5.8,5,6)、(3,2.6,4.2)、(5.8,2.6,4.2)，O 依次在 (4.4,3.6,6)、(3,5,4)、(5.8,5,4)、(3,2.6,2.2)。水分子 O 在原点，H 坐标为 (±0.757,0,0.586) Å，+z 是分角线，+x 是分子切向。将分角线对准局部外法向，0° 时分子切向对准框架第一切向。更换分子后需重新指定这两个向量。

```json mcp=structure_build_adsorption_sites case=facet_azimuths
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR.bare","adsorbate_path":"/project/H2O.xyz","output_dir":"/project/water","placement":{"site_indices":[0],"local_frame":{"frame_indices":[0,1,2],"outward_hint":[0,0,1]},"molecule_index":0,"molecule_axis":[0,0,1],"molecule_tangent":[1,0,0],"direction":"surface_normal","azimuth_angles_deg":[0,90,180,270,360]},"height":2.0}}
```

依次把返回的 `candidates[].path`、`manifest_path` 交给下例。每个角度单独保留来源，不能只靠文件哈希去重。检查各行的 `directed_site.reference_azimuth_degrees` 和 `bare_sha256`。每个新位点另用新目录；每份清单分别核对。下例半径比只适用于示范，顶位 Mg 是 0，水的 O 在第 8 行（从 0 数），实际取 `atom_identity_map`。

```json mcp=structure_adsorption_batch_preflight case=facet_equivalence
{"server":"structure","tool":"structure_adsorption_batch_preflight","arguments":{"structure_paths":["/project/water/POSCAR.ads_00_top","/project/water/POSCAR.ads_01_top","/project/water/POSCAR.ads_02_top","/project/water/POSCAR.ads_03_top","/project/water/POSCAR.ads_04_top"],"candidate_manifest_path":"/project/water/adsorption_candidates.json","adsorbate_bond_pairs":[[8,9],[8,10]],"adsorption":{"symprec_A":0.0001,"proper_rotations_only":true,"required_contacts":[[8,0]],"ranges":{"Mg-Mg":[0.45,1.2],"Mg-O":[0.5,1.3],"O-O":[0.5,1.3],"H-Mg":[0.5,1.2],"H-O":[0.65,1.3],"H-H":[0.5,1.2]}}}}
```

先核对 `problems`、`review_reasons`、`adsorption.image_min_A`、`coverage_per_A2`（每投影面积，不是位点占有率）。再按 `equivalence.groups` 的原始零基索引各取通过检查的一项，保留其余文件供复核；`skipped` 不是等价省略。氢可交换时 0/180/360° 与 90/270° 各成一组；若同位素或标签要求固定顺序，设 `preserve_adsorbate_order=true`。初态等价不能证明弛豫后合并、稳定性或能量相同。

只导出代表构型时，在新目录对同一裸态、同一位点重放 `azimuth_angles_deg=[0,90]`，用新清单回读两份 POSCAR 并核对裸态摘要、映射和坐标。换成桥位 [0,1] 并要求水 O 同时接触两个 Mg 时，本例还会接近基底 O（索引 4）。此时几何分组仍可读，但应先复核额外接触，不直接把各组首项送去计算。

## 两个吸附构型的几何差异 · 分子转动、整体平移与位点迁移

沿用上面的水分子。先确认两份候选来自同一裸态、同一分子和相同晶胞；两者各自按清单核对后，再把第一份作为参照。按参照行序列出它们在第二份里的行号，`adsorption.axis` 指定目标中有方向的两行 H。只有逐原子对应不变才能直接照用示例编号。

```json mcp=structure_adsorption_preflight case=facet_pose_delta
{"server":"structure","tool":"structure_adsorption_preflight","arguments":{"candidate_manifest_path":"/project/water/adsorption_candidates.json","adsorbate_bond_pairs":[[8,9],[8,10]],"adsorption":{"required_contacts":[[8,0]],"ranges":{"Mg-Mg":[0.45,1.2],"Mg-O":[0.5,1.3],"O-O":[0.5,1.3],"H-Mg":[0.5,1.2],"H-O":[0.65,1.3],"H-H":[0.5,1.2]},"axis":[9,10]},"reference":{"path":"/project/water/POSCAR.ads_00_top","target_indices":[0,1,2,3,4,5,6,7,8,9,10]},"structure_path":"/project/water/POSCAR.ads_01_top"}}
```

本例 `reference_comparison.orientation_change_deg` 为 90°，但 `directed_site.motion` 的结合原子相对高度和切向滑移都为零。单轴夹角不反映绕该轴的自转，也不能证明同元素原子可互换。整体平移跨过周期边界时，位点位移可以非零；对照扣除基底漂移后的质心切向位移 `site_migration_A` 和逐边接触变化，再判断是否换位。局部 `adsorption.com_height_A` 相对指定表面原子的最高投影，`directed_site.local_heights` 相对位点中心，二者零点不一定相同。

几何不同的两份不能直接对比力。若每份各有同几何、同约束的两组力，分别用 `mlip_compare_model_agreement.aligned_frames`，传相应行映射、吸附物行和 `adsorption.normal`。将 `rigid.raw` 中的质心力矩向量 `torque_ev` 点乘单位外法向才是绕法向的分量（eV）。缺少力时只描述位姿，不推断力矩或稳定性。

## 从裸态生成一组可复核的初始几何

导出 POSCAR 会按元素分组。重新打开后按 `scientific_lineage.interface_export` 中的 `binding_site_id` 和 `substrate_site_ids` 追踪锚点及基底，核对元素和坐标，不能沿用导出前的行号。

本例在项目源码环境运行，临时构造一个沿 x 周期、侧面朝 +y 的局部片段。用 `read_xyz_structure("structure", path.name, path.read_bytes())` 分别读入实际基底和非周期分子即可替换示例。真实位点须按结构选定，不能照抄索引。基底含 `atom_id` 等逐原子属性时，分子也需显式给出同名属性，使用可追溯的独立编号。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from chem_compute_core.project_structure_io import read_xyz_structure
from chem_compute_core.project_structure_candidates import (
    geometry_from_source, preview_structure_candidate, serialize_structure_candidate,
)

slab = read_xyz_structure("structure", "bare.extxyz", (
    b'3\nLattice="10 0 0 0 12 0 0 0 15" pbc="T F F" Properties=species:S:1:pos:R:3\n'
    b'C 9.5 6 4\nC 0.5 6 4\nC 9.5 6 5\n'
))
mol = read_xyz_structure("structure", "guest.xyz", b"3\nfixture\nC 0 0 0\nN 1 0 1\nN -1 0 1\n")
ids = slab["site_ids"]
params = dict(
    height_reference="local_site", binding_site_ids=ids[:2], frame_site_ids=ids[:3],
    outward_hint=[0, 1, 0], height=2.0, molecule_index=0,
    adsorbate_geometry=geometry_from_source(mol), molecule_axis=[0, 0, 1],
    molecule_tangent=[1, 0, 0], direction="surface_normal", minimum_distance=1.0,
)
poses = {}
for angle in [0, 90, 180, 270, 360]:
    preview = preview_structure_candidate(
        slab, None, "adsorbate", dict(params, azimuth_degrees=angle)
    )
    report = preview["contact_report"]
    if report["too_close_count"] or report["periodic_image"]["too_close_count"]:
        print(angle, report["nearest_pair"], report["periodic_image"]["nearest_pair"])
        continue
    key = preview["lineage"]["interface_pair"]["pose_sha256"]
    poses.setdefault(key, (angle, preview))
assert [angle for angle, _ in poses.values()] == [0, 90]
chosen = next(iter(poses.values()))[1]
with TemporaryDirectory() as work:
    for label, geometry in [("bare", geometry_from_source(slab)), ("adsorbed", chosen["geometry"])]:
        saved = serialize_structure_candidate(slab, geometry, "extxyz")
        path = Path(work) / (label + ".extxyz")
        path.write_bytes(saved["content"])
        reopened = read_xyz_structure("structure", path.name, path.read_bytes())
        assert reopened["symbols"] == geometry["symbols"]
        assert reopened["pbc"] == [True, False, False]
        assert reopened["site_ids"] == list(saved["lineage"]["site_mapping"].values())
```

- `frame_site_ids` 按原点、切向参考、平面参考排列。前三点定义切平面，`outward_hint` 只选择法向符号。结合中心是 `binding_site_ids` 的局部周期质心，必须含原点。出现半周期歧义、绕环不一致、共线或提示与法向垂直时换一组可定位的近邻。这里采用 [ASE 的最小镜像及约化晶格算法](https://ase-lib.org/ase/geometry.html)，只在声明的周期方向找镜像。
- `molecule_axis` 和 `molecule_tangent` 是原分子中的向量。前者对准外法向，后者去掉轴向分量后对准第一切向，再围绕外法向按右手规则旋转 `azimuth_degrees`。结合原子距局部质心 `height` Å。单原子或仅做平移时，可同时省略两向量、`direction` 和转角。先检查分子是否完整、分子轴与期望构型是否相符。角度或高度扫描需保存参数和失败点。
- `pose_sha256` 按同一裸态和精确到小数点后 8 位的带元素坐标去重，忽略同元素置换。只作重复几何提示。不能据此合并不同电荷、自旋、约束、同位素、化学标记状态或声称空间群等价。先比较 `bare_geometry_sha256`，有多重覆盖时它指向本步加入新分子前的结构。
- `nearest_pair` 给出截断内的最近原子和晶格平移，`periodic_image` 另查分子与自身周期像。阈值仅筛查几何近接。未见碰撞不能证明键合、受力合理或能量最低。没有力和能量数据时不能推断力矩或势能面。
- 以新路径保存，核对格式损失和固定层。工作区转换保留 `scientific_lineage.steps` 中的 `site_mapping` 与 `adsorbate_site_mapping`，来源需分别解读。末步吸附导出到 ExtXYZ、XYZ 或 POSCAR 时，`interface_export` 记录读回 ID 和内容哈希。显式坐标编辑后需重查接触、冻结原子与位点。XYZ 会丢失周期信息，POSCAR 会施加三维周期，部分周期体系优先保留 ExtXYZ。

## 核对定向平面候选

局部位姿还会拒绝结合原子越过最近周期像、`atom_id` 或 `id` 冲突。保留原始编号与新编号的对应关系，再重新预览。若要接续 MD，先核对目标引擎的周期边界。当前 MD 界面分析针对三向周期轨迹，不能为通过读入检查而改写一维管壁的周期标记。

在已有[定向桥位示例](../SKILL.md)输出中，用实际的 `manifest_path` 和候选路径替换下列路径。检查 `directed_site` 的裸态摘要、结合原子与目标基底索引。原子重排时这些索引跟随显式参考映射，参考坐标仍是初始值。出现 `candidate_placement` 错误时恢复同批原始清单与结构，禁止按元素猜测来源。下游另查 `status`、`problems` 和 `review_reasons`。

```json mcp=structure_adsorption_preflight case=directed_identity
{
  "structure_path":"bridge/POSCAR.ads_00_bridge",
  "candidate_manifest_path":"bridge/adsorption_candidates.json"
}
```

有完整初态和末态时，按[端点比较示例](workflows.md)提供体系适用的 `adsorption` 判据和原子分组，将 `reference.path` 设为清单对应的初态，`reference.target_indices` 给出初态各原子在末态的零基索引。缺少判据会返回 `invalid`。相同晶胞下，`directed_site.motion` 给出锚点整体位移、锚点原子相对中心的最大运动及扣除锚点漂移后的结合原子切向滑移与高度变化，长度均为 Å。它们只反映端点之间的最短镜像位移，不追踪中间路径。晶胞变化或镜像方向有歧义时查看 `reason`，不把缺失值写成零。

## 从已删除的空位放置分子

对每个母体位点分别执行 `structure_build_defect`（`defect_type="vacancy"`，母体零基行号）。保持裸态文件不变，把返回的 `output_path` 用作 `slab_path`，原始母体文件用作 `parent_path`，将下例整个 `builder_receipt` 替换为该次回执。不能把已删除的母体行号直接当作 `site_indices`，后者指**当前裸态仍在的原子**。

```json mcp=structure_build_adsorption_sites case=vacancy_source
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/vac.vasp","adsorbate_path":"/project/CO.xyz","output_dir":"/project/vac-CO","placement":{"vacancy_source":{"parent_path":"/project/POSCAR","builder_receipt":{"builder_receipt_id":"replace","operation":"build_defect_candidate","parent_refs":["replace"],"output_hash":"replace","operation_parameters":{"defect_type":"vacancy","site_index":4},"tool_backend":"chem-structure.local-builder"}},"molecule_index":0,"molecule_axis":[0,0,1],"direction":"surface_normal"},"height":1.8}}
```

结合原子沿朝向 c 的 a×b 法向从移除前的位置抬高（Å），跨边界时使用完整 c 向量展开。此方式不使用 `local_frame`，不会自动判定是否为表面空位。原始母体、裸态或原子顺序有变化时恢复对应回执和文件，不能按元素猜映射。按上文进行清单预检，检查 `directed_site.vacancy` 的母体行、移除坐标、裸态到母体映射以及 `bare_sha256`。空位没有实际支撑原子，无法跟踪该原子的位移。VASP 裸态推荐用同一来源对象作为 `defect_source`；吸附态用候选文件和清单，核对 `modeling_source.directed_site` 后分别编译。比较吸附能时每个吸附态都要配本身的裸态。

## 单 OH → 双 OH：原位是否保留？

不要把 29 个原子的文件作为 31 个原子的完整 `reference`，也不要把带 OH 的面声明成 `clean_slab`。先从同一母面、相同位点表的构建记录确定**两份文件摘要、共同原子映射、新增片段**。没有记录就保留未知，不能凭最近的 O 或编号相同认领。下面只核零基 Cu(111) 初猜：两边 Cu 为 0–26，冻结 0–8，沿 a、b 周期；旧 OH 在目标中排第二，新 OH 排第一。分别调用 `structure_adsorption_batch_preflight`，不传 `reference`，`xy_centering_policy="off"`，`require_selective_dynamics=true`，显式指定上述基底和冻结行；`adsorbate_indices` 为其余行，`adsorbate_bond_pairs` 和 `adsorption.fragments` 均为单组 `[[27,28]]` 或双组 `[[27,28],[29,30]]`，`molecule_count` 对应 1 或 2。只用两边相同、完整的元素对 `ranges`。

对已授权的本地 POSCAR，从各自 `results` 取一行，显式传入源、目标文件路径和构建时 SHA-256；不另存子结构。此例只接受相同原点下按面内周期折回后不变的共同部分。

```python
from hashlib import sha256
from io import StringIO
from pathlib import Path
from ase.geometry import find_mic
from ase.io import read
import numpy as np

def check_added_oh(rows, paths, hashes, common, added):
    if (not isinstance(common, list) or not isinstance(added, list)
            or len(common) != 29 or len(added) != 2
            or any(type(i) is not int for i in common + added)
            or sorted(common + added) != list(range(31))
            or sorted(common[:27]) != list(range(27))):
        return "共同映射或新增编号待核"
    old, new = rows
    keep = common[27:]
    frames = []
    for row, path, pin, groups in zip(rows, paths, hashes, [[[27,28]], [keep, added]], strict=True):
        data = Path(path).read_bytes()
        if not (sha256(data).hexdigest() == pin == row["source_poscar_sha256"]):
            return "来源待核"
        if row["status"] != "ok":
            return row["problems"] + row["review_reasons"]
        a = read(StringIO(data.decode()), format="vasp")
        d = row["adsorption"]
        if (len(a) != 27 + 2*len(groups) or a[:27].get_chemical_symbols() != ["Cu"]*27
                or any(a[g].get_chemical_symbols() != ["O", "H"] for g in groups)
                or sorted(d["component_indices"]) != sorted(groups)
                or d["incomplete"] or d["policy"].get("pair_ranges")
                or row["selective_dynamics"]["actual_fixed_indices"] != list(range(9))
                or row["selective_dynamics"]["partially_fixed_indices"]
                or not row["selective_dynamics"]["exact_fixed_mask"]):
            return "片段、判据或冻结层待核"
        frames.append(a)
    a, b = frames
    def mask(row, indices):
        axes = row["selective_dynamics"]["frozen_direct_axes"]
        return [axes.get(str(i), []) for i in indices]
    if (mask(old, range(29)) != mask(new, common)
            or not np.allclose(a.cell, b.cell, atol=1e-7, rtol=0)):
        return "母面或约束待核"
    x, y = old["adsorption"], new["adsorption"]
    mapped = sorted([common[i], common[j]] for i,j in x["contacts"])
    actual = sorted(pair for pair in y["contacts"] if pair[0] in keep)
    _, dr = find_mic(b.positions[common] - a.positions, a.cell, pbc=(True, True, False))
    if (x["policy"]["ranges"] != y["policy"]["ranges"] or not mapped
            or mapped != actual or max(dr) > 1e-6):
        return "原位或共同几何待核"
    return dict(common=common, retained=keep, contacts=actual, added=added, sources=hashes,
                added_contacts=[e for e in y["contacts"] if e[0] in added],
                spacing_A=y["fragment_clearance"]["between_min_A"])
```

示例调用：`check_added_oh([single, dual], [src, dst], [src_sha, dst_sha], list(range(27))+[29,30], [27,28])`。原位改变或共同原子发生弛豫时，不自动另选 OH；回看原子谱系和各自等组成的轨迹。间距只能筛近邻和远邻，不能给出增量吸附能、稳定性或中间过程的原子交换。
