# 快照 73 既有 AI 审阅笔记，待人工确认

## A/B/C 配对回放

在 `chem_compute_list_tools` 找到 `chem_compute_campaign_evidence_matrix` 的完整定义后调用。以下是受控回执样例，A 为直接 DFT，B 为高度扫描后 DFT。C 缺失。B 首次失败、第二次验收、随后重复执行失败。回放预期 B 首次最大活动原子力为 3 eV/Å，三次共 15 次 SCF，4 CPU·h。验收撤回时提供 `withdrawal_source_ref`，从同一组原始回执重放，仍计入失败和重复执行的资源。

每个配对需要相同母结构、晶面、物种、DFT 设置、验收规则与计算环境。提供实际 DFT 硬件。有可复核标识时，在母结构和作业回执同时填写 `dft_resource_profile` 和 `clean_reference_sha256`。列明 `rotation_group`，避免亲本、相同几何或旋转变体跨金属留出边界。模型版本等抽样标签取自冻结的 `origins`。金属、晶面和物种始终划分抽样总体，`stratify_by` 可进一步细分。

在 `paired-dft.v2` 中，`acceptance_attempt` 指向首个仍有效的验收，`state` 保留最近执行状态。读 `metrics.*.delta` 时以 B−A 或 C−A 为准。它先在亲本内平均，再让每个亲本贡献相同权重。t 区间要求独立亲本，样本少时仅作描述。`finite_roster` 按整体样本框的分层容量加权，缺任一已抽样的差值时，估计及标准误留空。验收和身份的 `roster_bounds` 对全名册每个候选等权，`parent_roster_bounds` 对全名册的亲本组等权。二者都把未抽取和无标签的结果取最有利与最不利值。跨晶面或物种时可按 `metal` 看汇总行，其 `facet` 和 `adsorbate` 为空。用各臂 `roster_acceptance_bounds` 查看分母包含未抽取候选的成功率界，再核对观测核时、已决样本和配对差值。读 `decision_reasons` 定位待补的对照、资源或资格证据。

把共享洁净基底和一次性模型加载保留为独立的任务系统，设置 `cost_only=true` 使其仍计入资源统计和工作流费用。候选资格指标的分母仅包含候选系统。使用 `paired.overhead_system_ids` 引用这些系统，按 `shared` 或 A/B/C 归属，同一系统只引用一次。共享费用尚未摊给各层时，配对报告保留资源差值并暂缓给出工作流优先建议。需要端到端成本时，为各方案分别列出 `efficiency.workflows[].stages`，每个方案内共享步骤只列一次。以报告的 DFT CPU·h、MLIP CPU·h、GPU·h、模型加载秒及明确币种的费用为单位。

`overhead_allocation` 可为每个费用组提供实际受益权重。示例的共享账单是 2 CPU·h，`none` 保留余额 2，`equal` 每臂分得 2/3，`usage` 按 1:2:1 分得 0.5、1、0.5 CPU·h。删掉 C 的权重可复现未闭合分摊，此时 `usage` 保留未分余额下界 2，上界未知，`conserved=false`。补齐权重后用原回执重放。资源仍在消耗时，账单上界保持未知。只有观测窗完整时才设置 `closed=true`。

每个对照的 `dft_cost_sensitivity` 报告三种口径的核时范围和可确定的每有效结果核时。覆盖全部受益候选的对照将 `usage` 计入优先级判定。局部对照只知道可能分得零到全额，实际用了多少仍未知。亲本 t 区间描述尝试回执里的直接成本差，分摊后的总账费用以三种口径分别比较。

ML 选样回填使用 `mlip_compare_model_agreement` 的原始 `paired` 与 `paired_sha256`。传入更新过的、通过设计哈希复核的筛选回执，再与已有的 DFT 尝试回执配对。按 `screen_sha256` 读去重后的 `paired.screening`。`finite_pool_bounds` 保留上游最坏情形界，有完整普查证据时上下界相等。抽样区间和标准误仍在独立字段。上下界需分别满足召回下限和错淘上限，才可支持优先级判定。跨池差值需共同参照和可支持的联合误差模型。遇到哈希错配时重新读取原回执或按原抽样设计回填，检查母结构与方法身份后重试。排序和初始力用于筛选候选，验收与计费看各自回执。 [AdsorbML 对照设计](https://arxiv.org/html/2211.16486v3) · [分层抽样](https://online.stat.psu.edu/stat506/Lesson06) · [Slurm 计费字段](https://slurm.schedmd.com/sacct.html)

```json mcp=chem_compute_campaign_evidence_matrix case=paired-retry-overhead
{
  "tasks": [
    {"system_id":"direct","pair_id":"pair","arm":"A","attempt":1,"state":"COMPLETED","submitted":true,"accepted":true,"result_id":"r-a","initial_hash":"initial","parent_id":"surface","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"host","first_force":2,"scf_iterations":20,"ionic_steps":4,"dft_core_hours":4},
    {"system_id":"height","pair_id":"pair","arm":"B","attempt":1,"state":"FAILED","submitted":true,"initial_hash":"initial","parent_id":"surface","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"host","first_force":3,"scf_iterations":5,"ionic_steps":1,"dft_core_hours":1},
    {"system_id":"height","pair_id":"pair","arm":"B","attempt":2,"state":"COMPLETED","accepted":true,"result_id":"r-b","initial_hash":"initial","parent_id":"surface","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"host","first_force":1,"scf_iterations":8,"ionic_steps":2,"dft_core_hours":2},
    {"system_id":"height","pair_id":"pair","arm":"B","attempt":3,"state":"FAILED","initial_hash":"initial","parent_id":"surface","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"host","first_force":4,"scf_iterations":2,"ionic_steps":1,"dft_core_hours":1},
    {"system_id":"clean-slab","attempt":1,"state":"COMPLETED","cost_only":true,"submitted":true,"dft_core_hours":2,"mlip_cpu_hours":0,"gpu_hours":0,"model_load_s":0},
    {"system_id":"model-start","attempt":1,"state":"COMPLETED","cost_only":true,"dft_core_hours":0,"mlip_cpu_hours":1,"gpu_hours":0.5,"model_load_s":18}
  ],
  "efficiency":{"closed":true,"workflows":[{"id":"height-with-setup","stages":["clean-slab","model-start","height"],"currency":"CNY"}]},
  "paired":{
    "from_tasks":true,
    "closed":true,
    "holdout_metals":["Cu"],
    "origins":[{"pair_id":"pair","initial_hash":"initial","parent_id":"surface","metal":"Cu","facet":"111","adsorbate":"NO","dft_settings_hash":"pbe","acceptance_rule":"intact","environment":"cpu","hardware":"host"}],
    "overhead_system_ids":{"shared":["clean-slab"],"B":["model-start"]},
    "overhead_allocation":{"shared":{"usage":{"A":1,"B":2,"C":1}},"B":{"usage":{"B":3}}}
  }
}
```

## review:R17 · Slurm 批作业退出码的含义

Slurm 的 ExitCode 用冒号分隔进程退出状态和终止信号。sbatch 记录批处理脚本状态，srun 记录它所执行命令的状态。

**适用限制**　记录作业与作业步标识并联读脚本。脚本最后返回 0 仍可能掩盖中间步骤失败，科学结果还需读引擎输出。

定位 2026-12-13 / R17 · DOI 未登记

文件 `integration/objects/de/dec8251f0ccb60b4d7b0bf5e2923b769b50d4e8a838da24137eb6e94ab0cdc68` · 记录指纹 `7395dc35884db6361a114161e5ce784b73049b749a03572daff8dd76f4b236e8`

用 `python3 -B search.py --mode lexical --action trace review:R17 --json` 核对绑定来源。

## review:R18 · 调度完成与计算质量

Slurm 将所有节点以零退出码完成的作业标成 COMPLETED。FAILED 可能源于非零退出或其他失败条件。

**适用限制**　把调度状态、引擎正常终止、数值收敛和目标物理量分别记录。只看到 COMPLETED 不能据此验收科学结果。

定位 2026-12-13 / R18 · DOI 未登记

文件 `integration/objects/bc/bc647b9c7b1630066b7ca16ff2ceef597ca226166fce575fe824f1f380f2b146` · 记录指纹 `1f44799b57dee3e513a067f0a1b7badebf14a35a165f5c1b75e16f939aaa62bb`

用 `python3 -B search.py --mode lexical --action trace review:R18 --json` 核对绑定来源。

## review:R33 · 排队状态的解释

Slurm 的 Priority 表示相关分区或高级预约中存在更高优先级的作业。若有多个阻碍，调度器可能只展示此次调度遇到的一项原因。

**适用限制**　记录作业号、查询时间、分区和状态变化。单次原因码不能证明资源请求无误，也不能独立预测起跑时间。该状态不说明物理或化学输入有误。

定位 2026-12-13 / R33 · DOI 未登记

文件 `integration/objects/86/8621a56bb6af6556beb7cfc9c4185d918d1a0c4b0ddb29c343ee7f76bd0acf1d` · 记录指纹 `1418dc5b017c4171e2ed22cbba89cac9d0938c4547bb38d0c3be9796cb59bf03`

用 `python3 -B search.py --mode lexical --action trace review:R33 --json` 核对绑定来源。

## review:R49 · 自动化分子工作流的成功率解释

论文比较结构化工具调用与任务分解在给定基准上的完成情况。任务分解会改变模型在这些基准上的表现。

**适用限制**　需区分流程成功、数值一致和科学解释。原文基准上的高分不代表本机新任务或其他工具版本已验证。

定位 Abstract (part 0) · Conclusions · ¶35 (part 36) · DOI 10.1038/s42004-025-01776-9

文件 `integration/objects/98/984dc58e7dcbd56fd800f47659824073b97348a9269f4d9f27dd17a9e8fbdd47` · 记录指纹 `60a45ae4c10afdc770bc2b8b5f9640265950e91fc952784587e8cda71fd6a973`

用 `python3 -B search.py --mode lexical --action trace review:R49 --json` 核对绑定来源。

## review:R51 · 自动化材料工作流的证据层次

这篇展望讨论材料研发中将自动化与人工智能结合的动机和方向。

**适用限制**　作为工作流设计背景使用。文中的前景判断不能充当本程序吞吐量、成功率或材料性能的测量结果。

定位 Abstract (part 0) · Conclusions and outlook · ¶19 (part 20) · DOI 10.1039/c9sc03766g

文件 `integration/objects/60/60d504d82389f9c9c928056ba8e0d2f56f2c4424cf1ad4dda653a897ff258dea` · 记录指纹 `88e37d27f24a1b8b37ce460bc7b11b91574d5b6ad2a4fa2de9753b6f06e9af75`

用 `python3 -B search.py --mode lexical --action trace review:R51 --json` 核对绑定来源。

## review:R69 · Q-Chem 过渡态优化处置后仍达到几何循环上限

同目录的原始和改写输入显示 SCF 算法从 diis 改为 diis_gdm，几何循环上限仍为 200。custodian 两次记录 out_of_opt_cycles，第二次未给动作。输出在第 200 个几何循环后出现致命错误。测试定义预期该任务失败。

**适用限制**　同一归档没有独立成功复跑。电子算法变化不能证明几何优化成功，不能据此认定过渡态。只核查了测试定义，没有执行第三方测试。

定位 tests/test_data/qchem/failed_qchem_task_dir/outputs/mol.qout.gz @ 6049013 (part 0) · DOI 未登记

文件 `integration/objects/cb/cb7de3ccfb388e56f0b081453593c5cd7f63a8b9a7ae2344f5cca7f025837474` · 记录指纹 `c3b2323a20f35f749c59cbac44ef5b7061f7713c006835a5bfbc0730bd9dbd97`

用 `python3 -B search.py --mode lexical --action trace review:R69 --json` 核对绑定来源。

## review:R70 · Si HSE 静态与两条能带路径均不足以证明弛豫

三个作业共用逐字节一致的 POSCAR。静态、均匀路径和线性路径的 NSW 依次为 1、0、0。三个输出各有一次电子停止标记，无离子收敛标记。线性路径两个原子共六个力分量为 NaN，其余作业打印为零。

**适用限制**　该测试从给定结构建立能带流程，未提供独立的弛豫轨迹。非有限数及打印零均不得用作结构收敛证据。

定位 tests/test_data/vasp/Si_hse_band_structure/hse_band_structure_line/outputs/OUTCAR.gz (part 0) · DOI 未登记

文件 `integration/objects/b8/b83f5578527756f056082447750875bb17fbb37b8b5125ba5acec356a9ae30d6` · 记录指纹 `c63d192c9bfb40a93b6dfd57503fa577ceef6b75372d3f62511b7d2fbf383a79`

用 `python3 -B search.py --mode lexical --action trace review:R70 --json` 核对绑定来源。

## review:R73 · Atomate2 的错误处理、作业记录与更正范围

VASP 章节分别说明输入集、输出解析与任务运行监控。custodian 记录错误处理动作，不能据此推断最终输出已收敛。出版商更正仅把作者名改为 Aakash A. Naik，未在该更正中改写算法说明。

**适用限制**　文献概述不能替代所装版本和具体任务的实际输出。库中 Q-Chem 过渡态优化案例是独立反例，归档中的历史处置没有带来成功终止；该示例不用于评价 VASP 模块成功率。

定位 Atomate2 design philosophy and overview · ¶11 (part 11) · Atomate2 design philosophy and overview · ¶14 (part 14) · VASP · ¶34 (part 34) · DOI 10.1039/d5dd00019j

文件 `integration/objects/e8/e8a5760a4a957c795f918edeb2df9bcb10b977c8c6651e3614eccc9fb31da12e` · 记录指纹 `68f9b18376fa7d9f8f881c1957c70e48ff575ac8e0488d2c357e3795d3062dcd`

用 `python3 -B search.py --mode lexical --action trace review:R73 --json` 核对绑定来源。
