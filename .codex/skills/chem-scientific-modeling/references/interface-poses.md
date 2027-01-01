# 曲面和台阶上的局部位姿

先检查原始结构的晶胞、周期方向、层约束和原子顺序。管壁侧面、缺陷边缘或台阶不能直接用全局 z 高度描述。工作区结构候选的 `adsorbate` 操作可选 `height_reference="local_site"`。对于三维周期 POSCAR，可在现有定向吸附 MCP 指定局部法向。非三维周期结构或需控制完整方位角时，使用下方工作区候选接口。

## 曲面和氧化物台阶 · 局部吸附位姿，配对导出裸态和吸附态

以裸态 POSCAR 为保留的母体，将吸附态写入新目录。此合成例假定 0、1 是桥位两端，2 在相邻阶面，分子沿 +z；三个编号均为**裸态零基行号**，按实际几何替换。检查 `outward_hint` 与局部法向的符号，例如管壁朝 +y 时用 [0,1,0]。不传 `local_frame` 仍沿朝 c 的晶面法向抬高，单改分子 `direction` 不改变结合原子位置。

```json mcp=structure_build_adsorption_sites case=local_facet
{"server":"structure","tool":"structure_build_adsorption_sites","arguments":{"slab_path":"/project/POSCAR.bare","adsorbate_path":"/project/OH.xyz","output_dir":"/project/step-pair","placement":{"site_indices":[0,1],"local_frame":{"frame_indices":[0,1,2],"outward_hint":[0,0,1]},"molecule_index":0,"molecule_axis":[0,0,1],"direction":"surface_normal"},"height":2.0}}
```

首个框架原子必须属于结合位点，另两个依次定切向和切平面。用下方 `structure_adsorption_preflight` 对照清单和输出 POSCAR，核对 `directed_site.bare_sha256`、`frame_indices` 和 `atom_identity_map` 的母体、分子来源，不能按元素猜氧原子归属。`directed_site.local_heights` 沿初始局部法向、以当前位点中心为零测结合原子、质心和最低原子高度（Å）。局部模式的高度筛查取该最低值，`height_summary.min_height_above_slab` 仍是全局对照。最短跨组距离、周期镜像及真空需另查。给出完整初末映射时 `motion` 扣除位点平移，但不消除局部表面转动。刚体初猜和几何诊断不等于位点或能量验收。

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
