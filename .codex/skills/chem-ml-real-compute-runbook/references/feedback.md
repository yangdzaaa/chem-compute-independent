# 下一轮补算与回填

## 从计算回执更新训练表

用 `ml_data_prepare_collected_label_update` 从已完成的任务及原始文件派生标签。不同 pH、电位等条件可将不同 `request_id` 指向同一已完成的参与任务，`label_splits` 保持一致。各条件保留独立标签和来源，公共参照只作为来源。仅改变请求名、边名或状态顺序不能产生第二条独立观测。使用返回的 `replay_request` 调用 `ml_data_materialize_collected_label_update`，中断后只重放相同请求。文件、物种、方法或任务身份不符时先核对来源。

用 `ml_train_plan_collected_next_round` 复核回填。单标签的 `label_task_bindings` 沿用任务到摘要的映射，多标签传同一任务对应的摘要数组。程序重新比对原件、队列、划分和 CSV。多条件标签不能当作多个独立结构评价泛化能力。回填不触发训练或提交。

## 选择补算候选

如需按预测物理量选择，在 `round_budget.objective` 中填 `target_column`、`unit` 以及 `mode`。每个候选必须有同单位的 `prediction`。支持最小值 `minimize`、最大值 `maximize`、距 `value` 最近的 `target`、距闭区间 `[lower, upper]` 最近的 `interval`。同分按原采集分数和候选标识排序。`lower_limit`、`upper_limit` 和 `max_uncertainty` 是硬约束。单位由调用方确认，不做单位换算。

## 分帧复算

见主指南的 `mlip_score_structure` 示例 `frame_window`。遇到 `new_frame_budget_exhausted` 时保留检查点和输入摘要，用原范围继续；`evaluated_thread_counts` 只统计已评分且有记录的帧。紧凑结果的 `adsorption_summary.initial.raw`、`active` 各自保留合力、全体、吸附物与基底最大力及零基原子编号，另有吸附物力模均值、均方根与标准差。比较时保持法向、分组和约束一致。

## 预算示例

在 `ml-train/ml_train_rank_candidates` 输入中，用同一数据版本、目标、单位和分组划分的评估请求替换 `evaluation_request`。例中候选分数为演示值，实际使用时一并换成可追溯预测。省略 `request.round_budget` 沿用原有排序。

```json mcp=ml_train_rank_candidates case=budgeted-round
{
  "project_root": "<project_root>",
  "evaluation_request": {
    "request_id": "evaluation.fixture",
    "input_preview": {
      "preview_id": "prepare.fixture.preview",
      "request_id": "prepare.fixture",
      "task_family": "active_learning",
      "method_profile_ref": "method.ml.fixture",
      "method_profile_sha256": "<sha256>",
      "dataset_ref": "dataset.preview.fixture",
      "dataset_snapshot": {
        "dataset_id": "dataset.preview.fixture",
        "content_hash": "<sha256>",
        "row_count": 4,
        "source_refs": ["source.synthetic"],
        "source_hashes": [{"source_ref":"source.synthetic","source_path":"<project_root>/labels.csv","content_hash_algorithm":"sha256","content_hash":"<sha256>"}],
        "split_strategy": {"strategy_id":"split.fixture","strategy":"fixed_column","split_column":"split","method_profile_ref":"method.split.fixture","source_refs":["source.split"],"group_columns":["structure_group","reaction_group"],"seed":null},
        "feature_recipe": {"recipe_id":"recipe.fixture","feature_columns":["feature"],"target_column":"target","method_profile_ref":"method.feature.fixture","source_refs":["source.feature"],"excluded_columns":[]},
        "reproducibility": {
          "content_hash_algorithm": "sha256",
          "schema_hash": "<sha256>",
          "row_order_hash": "<sha256>",
          "feature_recipe_ref": "recipe.fixture",
          "split_strategy_ref": "split.fixture",
          "source_hash_refs": ["source.synthetic"]
        }
      },
      "target_spec": {"column":"target"},
      "feature_spec": {"columns":["feature"]},
      "split_spec": {
        "strategy": "fixed_column",
        "split_column": "split",
        "method_profile_ref": "method.split.fixture",
        "seed": null,
        "split_refs": {"test":"dataset.preview.fixture.split.test","train":"dataset.preview.fixture.split.train","validation":"dataset.preview.fixture.split.validation"},
        "group_columns": ["structure_group","reaction_group"]
      },
      "benchmark_suite_ref": "benchmark.fixture",
      "planned_input_roles": ["dataset_snapshot","target_spec","feature_spec","split_spec","benchmark_suite"],
      "dataset_validated": true,
      "input_object_ready": true,
      "source_refs": ["source.synthetic"]
    },
    "model_family": "random_forest",
    "training_profile_ref": "training.fixture",
    "metrics": ["mae_ev"],
    "metric_results": {"mae_ev":0.2},
    "metric_directions": {"mae_ev":"lower_is_better"},
    "benchmark_metric_targets": {"mae_ev":0.25},
    "resource_profile": {"profile_id":"budget.fixture","runner_kind":"local_small_run","cpu_cores":1,"memory_gb":1,"max_walltime_minutes":5,"max_train_rows":2,"max_validation_rows":1,"random_seed":17},
    "stop_conditions": [{"condition_id":"stop.fixture","kind":"walltime_limit","max_walltime_minutes":5,"reason":"synthetic preview budget"}],
    "model_output_contract": {"contract_id":"output.fixture","model_artifact_ref":"model.preview.fixture","prediction_schema":{"prediction":"float","uncertainty":"float"},"target_column":"target","feature_columns":["feature"],"serialization_format":"json"},
    "source_refs": ["metrics.synthetic"]
  },
  "request": {
    "request_id": "ranking.synthetic", "candidate_pool_ref": "pool.synthetic",
    "benchmark_payload": {
      "benchmark_id": "benchmark.synthetic", "metrics": {"mae_ev": 0.2},
      "candidate_scores": [
        {"candidate_ref": "candidate.a", "acquisition": 0.7, "uncertainty": 0.1},
        {"candidate_ref": "candidate.b", "acquisition": 0.9, "uncertainty": 0.3},
        {"candidate_ref": "candidate.c", "acquisition": 0.9, "uncertainty": 0.2}
      ],
      "limitations": ["caller supplied synthetic predictions"]
    },
    "acquisition_function": "expected_improvement",
    "selection_criteria": [{"criterion_id": "criterion.synthetic", "direction": "descending",
      "acquisition_function": "expected_improvement", "score_field": "acquisition",
      "uncertainty_field": "uncertainty", "evidence_refs": ["predictions.synthetic"],
      "rationale": "synthetic candidate selection"}],
    "source_refs": ["predictions.synthetic"], "top_k": 3,
    "round_budget": {
      "unit": "core_minute", "total": 30, "spent": 3, "reserved": 1, "max_new_parents": 1,
      "candidates": {
        "candidate.a": {"parent_ref": "a", "cost": 2},
        "candidate.b": {"parent_ref": "b", "cost": 4},
        "candidate.c": {"parent_ref": "b", "cost": 3}
      },
      "stability": {"previous_top": [["candidate.b"], ["candidate.b"]],
                    "independent_top": ["candidate.a"], "evidence_ref": "independent.dft"}
    }
  }
}
```

- 成本按同一种整数单位输入，先扣除已消耗和已预留量。每个候选单独计费，同一新母体只占一个新增名额。填写已有母体 `known_parent_refs`、留出母体 `held_out_parent_refs`、已排队或失败待核对候选 `exclude_candidates`。按采集分数依次选择可负担的候选，例中选 b 和 c，共 7 核分钟。只产生建议，不锁定预算或提交。
- 可选 `baseline` 含同口径的 `metric`、`value`、`direction`（`minimize` 或 `maximize`）及 `evidence_ref`。评估指标未优于基线，或至少两轮有序前列与当前及独立复核完全一致时，读取 `snapshot.bridge.round_decision.stop_reason`，停止派发。成本、基线和独立复核由调用方提供，需自行核实证据可比性。没有复核时省略 `stability`。
- 恢复时先用 `ml_train_validate_ranking` 重放原快照及摘要，刷新费用、在途与失效名单后再重新排名。重放历史预算不能证明当前仍有余额。分组原则见 [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)，成本建模可参考 [BoTorch](https://botorch.org/docs/tutorials/cost_aware_bayesian_optimization/)。这里采用确定性预算筛选，不估算成本模型。
