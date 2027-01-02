# 同一对水，哪一帧作用更强？

先问是否已有 **Boys–Bernardi 反校**（counterpoise，CP）记录。原始 `md_frozen_pair.interaction_kj_mol` **未做 BSSE 校正**。若有 ghost 单体或反校汇总，不可只报原始排序；也不能把 ghost 当普通物种送回三项差。

## 每帧只读复核

1. 按[冻结水对](workflows.md#界面轨迹与自由能调用)用 `chem_compute_campaign_plan_followups` 重读 AB、冻结 A、冻结 B，详情需包含三个任务。要求 `md_frozen_pair.status=observed`，核同一来源、步时、周期像与原子组。保留与 ghost 输入绑定的原始三项回执 **原文件**，重新序列化会更改 SHA。比较新旧的各角色、片段及日志摘要，冲突先排查。不要用三水簇或弛豫单体代替。
2. 每个构型分别取 A 有实核、B 仅提供基函数的单点及反向单点。下面只读小工具适用于已有中性闭壳层全电子水二聚体的 PySCF RKS 记录。仅传入明确授权的本地普通文件，不接受链接、上层跳转或超过 8 MiB 的单文件。不从记录内的路径找文件，不执行存档代码。

从 Skill 目录调用（Python 环境需 ASE）。参数是文件路径，不要求固定命名：

```bash
python scripts/check_frozen_water_cp.py "$original_receipt" \
  --original "$AB_log" "$A_log" "$B_log" \
  --center "$A_ghost_args" "$A_ghost_run" "$A_ghost_log" \
  --water "$B_ghost_args" "$B_ghost_run" "$B_ghost_log" \
  --summary "$summary"
```

`--center` 是 **A 实核**，`--water` 是 **B 实核**。各提供原 `local_run_python_env` 的参数 JSON、执行回执和原日志。支持的存档格式：

- `args[0]` 是请求 JSON 字符串：`read_sha256` 绑定三项回执，`source/step/time_ps/particle_ids` 与 AB 相同，`role`、`real_ids/ghost_ids` 标出分区；`geometry` 是带 ghost- 前缀的 PySCF 片段（Å），`charges` 是逐中心核电荷，`model` 是原打印模型。
- 执行回执的 `result.stdout` 是单个 JSON，含 `input_sha256`（请求字符串）、`sha256`（日志）、`converged/energy_ha/atom_charges/nelectron/spin/ao_per_site`。核对日志的打印坐标、电子态、核排斥、基组函数数、收敛能量、积分网格等级及 SCF 容差。无实核的 O/H 中心仍有基函数，单体仍只有 10 个电子。
- `--summary` 可省略。若提供，按 `rows[].original_receipt_sha256` 核对每帧的日志与能量，不按文件名或行号认领。冲突时弃用旧汇总；跨帧差值用核过的各帧重算。无 ghost 原件时省略相应选项，报告 `cp_status=unavailable`，不能从汇总倒推或补造证据。原三件不匹配则停止，不报原始数。

## 两帧和多个基组：按原件复核，不按行号相减

从 Skill 目录使用下例。每行输入沿用上一节的明确授权文件，不能传整理过的能量表或上次打印的结果。无需固定文件名；四行可以任意排序。只有一个基组时只传它的两个构型。

```python
from scripts.check_frozen_water_cp import compare

# original 为 [AB_log, A_log, B_log]；每组 ghost 为 [args_json, run_json, log]。
def files(receipt, original, center_ghost=None, water_ghost=None):
    return dict(path=receipt, raw_logs=original, center=center_ghost, water=water_ghost)

# 各变量是按 files(...) 准备的文件组。重读日志，不启动求解器。
report = compare(small_early, small_late, larger_early, larger_late)
print(report)
```

- 看 `rows` 的来源、模型、原子和各帧单值。只在同一轨迹段、种子、拓扑、中心与伙伴全局粒子及元素顺序一致，且帧号、步数、时间顺序相符时，读 `later_minus_earlier` 的**各基组内部**差值（kJ/mol）。若两帧能量都为负，差值为正表示后帧吸引减弱，为负表示增强。两个基组分别只有早帧和晚帧时没有差值，不能拼表。重复帧或基组内方法混用时，请分清来源再选两份。
- 跨基组讨论排序是否改变，必须先见 `same_raw_frames_except_basis=true`：同一时刻的 AB 片段摘要、选区、来源、RKS 泛函、网格等级与 SCF 容差匹配。这只核原始帧；还要分别检查每组有无 `cp_delta_kj_mol`。有一份 ghost 缺失或错帧时只保留该基组的原始差，不拿另一基组的反校结果补缺。此复核不证明不同版本、所有数值选项或基组极限等价。

## 如何回答

同一轨迹和同一组选定的氧、氢全局 ID 才能按同一对水比较，另核同一模型与数值设置。对照两帧的 `raw_kj_mol` 与 `counterpoise_kj_mol`；后者为 E(AB) − E(A 用 AB 基组) − E(B 用 AB 基组)。`correction_kj_mol` 为后者减前者。越负吸引越强。任一帧缺 CP，不把一帧校正值与另一帧原值混排。

若两列排序相反，明确报告两种排序，说明结论对基组误差敏感；不要选一列说是真实排序。相同网格等级不保证点数相同或积分收敛，若需定量结论还应独立核对更充分的基组和积分网格。这里只比较孤立冻结几何，不是溶液自由能或统计趋势。
