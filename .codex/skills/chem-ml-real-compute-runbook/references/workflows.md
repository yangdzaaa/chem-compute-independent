# 补算中断后怎样续做

先用 [预算排名示例](feedback.md) 的 `budgeted-round` 核对首轮输入。
`ml_train_validate_ranking` 只核验原快照及其摘要。恢复出原建议不会锁定预算，也不会自动扣除新回执。先对账，再用更新后的输入调用 `ml_train_rank_candidates`。

## 在同一轮中恢复

沿用示例的核分钟计费和目标值。假设 b 已完成，实际消耗 4，原先预留的 1 仍给另一项任务。

1. 在 `request.round_budget` 中设 `spent=7`、`reserved=1`，将 `candidate.b` 放入 `exclude_candidates`，将母体 `b` 放入 `known_parent_refs`。保留原始计价表和留出母体。
2. 本轮一个新母体的名额已经用完，将剩余 `max_new_parents` 设为 0。预期只建议 c，`planned_cost=3`，`new_parent_refs=[]`。若 c 也已在途，按其费用把 `reserved` 增至 4，并把 c 也排除。此时 a 需要新母体，预期 `stop_reason=new_parent_limit`，没有建议。
3. 如果作业是否启动仍不明，保留预留额和排除项，先核实原尝试。不要将预留额和同一笔已结算费用重复扣减。重试前另核对失败原因、允许的重试次数和剩余额度。

## 核对停止依据

在原示例上单独加入 `round_budget.baseline`，设 `metric=mae_ev`、`direction=minimize`、`value=0.2` 并提供可追溯的 `evidence_ref`。当前 MAE 与基线相等，预期 `baseline_not_improved`，计划成本为零。使用基线时，评估端也须在 `metric_directions` 明确方向，且排名和评估中的该指标值须一致。若证据冲突，回查同一目标、单位和划分的原始评估，再生成快照。只有排名稳定且独立复核支持时才能按 `ranking_confirmed` 停止。

## 分开核对回填

- 对 [静态标签](methods.md) 的 `single_point_feedback`，按方法、能量参考和电子态分别核对原帧、原子顺序、SCF 及单位。同一方法收到余下标签后续接该组的 `previous_import`。另一引擎或另一方法单独建组，留出母体不可转入训练。
- 对分组回归的 `predict_grouped_v1`，贪心选样只用首轮预算可支付的候选归一化树间分歧。回填时固定原始计划摘要，即使只更新在途状态，也要核对所选组、数量、逐项费用、单位和总预算。遇到 `acquisition_feedback_budget_mismatch`，取回原计划和原摘要，切勿改写费用后重算摘要。

## 恢复 DFT 帧的独立计数

在 [终态对照](../../chem-real-compute-orchestration/references/workflows.md#independent-endpoint-checks) 中，先核对每个指标的 `endpoint_observations`。`unkeyed_correct` 是缺少帧标识的行中预测正确的行数，`unkeyed` 是这类可比较行的总数。重复回填也会增加行数，不能据此估计独立准确率。只有匿名行时独立样本数为 0，准确率未知。

下面用一帧合成的原始力演示校准。单位为 eV/Å，分量 RMSE 为 0.1。复制该帧，改母体名并删掉副本的 `dft.observation_id`，应得到 `partial`，两行都有力误差，但 `calibration.unkeyed_observations=1`，仍只有一个母体，不建议调权。用原始回执补回同一帧标识，重复观测只计一次。不能用文件摘要、候选名或行号替代帧标识。同一文件的不同帧应各用稳定的标识。即使缺帧标识，也要保留已知的母体和来源关系以检查划分泄漏。

```json mcp=chem_compute_campaign_evidence_matrix case=force-observation
{
  "tasks": [],
  "validation": {
    "calibration": {"edges":[0.1],"holdout_metals":["Cu"],"group":"all","min_parents":2,"max_component_rmse":0.05,"rule_id":"example"},
    "frames": [{
      "candidate_id":"example","parent_id":"p1","metal":"Cu","adsorbate":"O","model_version":"v1","force_spread":0.2,
      "atom_map":[0,1],"normal":[0,0,1],"geometry_tolerance_angstrom":0.000001,"near_zero_ev_per_angstrom":0.00001,
      "ml":{"geometry":{"species":["Cu","O"],"cell_angstrom":[[3,0,0],[0,3,0],[0,0,12]],"pbc":[true,true,false],"positions_angstrom":[[0,0,0],[0,0,2]]},"force_basis":"raw","active_mask":[[0,0,0],[1,1,1]],"forces_ev_per_angstrom":[[0.1,0.1,0.1],[-0.1,-0.1,-0.1]],"charge":0,"magnetic_state":"ISPIN=1","weight_ref":"example"},
      "dft":{"observation_id":"example:initial","independent_label":true,"geometry":{"species":["Cu","O"],"cell_angstrom":[[3,0,0],[0,3,0],[0,0,12]],"pbc":[true,true,false],"positions_angstrom":[[0,0,0],[0,0,2]]},"force_basis":"raw","active_mask":[[0,0,0],[1,1,1]],"forces_ev_per_angstrom":[[0,0,0],[0,0,0]],"charge":0,"magnetic_state":"ISPIN=1","converged":true,"settings_hash":"pbe"}
    }]
  }
}
```
