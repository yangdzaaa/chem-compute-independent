# VASP 定胞动力学的受力时刻与预测坐标

## 适用条件

本页对应 `vasp.aimd.fixed-cell.andersen.v1`。从一条已收敛的定胞静态记录开始，坐标没有选择约束、初速度或预测器。初速度由 VASP 按 TEBEG 初始化，显式给出 RANDOM_SEED 的三个整数，后两项为零。相同种子便于复查，同一初速度仍须用原始数据核实。继续已有轨迹时请按[离子状态与随机碰撞](continuation.md)核对完整检查点。

需要支持 `-Dtbdyn` 的 VASP。使用 IBRION=0、ISIF=2、ISYM=-1、MDALGO=1、NBLOCK=1。NVE 取 ANDERSEN_PROB=0。NVT 用大于零且不超过 1 的碰撞概率，并令 TEEND 与 TEBEG 相同。概率按每个离子每步定义，从 REPORT 核对实际碰撞数。短 NVT 轨迹允许某些步甚至全程无碰撞。改变步长会改变单位时间的预期碰撞频率。Andersen 的随机碰撞影响真实动力学关联，输运分析应另做系综与耦合强度验证。

## 同帧配对

在此采样方案中，第 i 个受力构型对应 t = (i − 1) × POTIM，时间单位 fs。依次核对以下数据。

1. XML 中第一个 calculation 与初始结构对应。按原子顺序对比 XDATCAR，分数坐标允许相差整数晶格矢量。展开后的位移不能仅用两帧包裹坐标相减。
2. OUTCAR 编号电子循环内，需要显式收敛终止及其后的自由能、完整坐标与力表。XML 中的 e_fr_energy、forces 取自同一 calculation。训练标签使用电子自由能 F。不能用总能 E、E0 或末帧替换。
3. 固定晶胞且没有 Nosé 热浴项时，E = F + EK。用 XML 的全精度总能作统计，对照 OSZICAR 和 REPORT 的印刷精度。温度取 REPORT 的 T_inst。总能极差为 max(E) − min(E)，只用于至少两个观测的 NVE 序列。
4. 本次 VASP 6.2.1 的 CONTCAR 主坐标对应末次受力构型，预测器中的下一组坐标对应 XML 的 finalpos。后者没有配对力。几何恢复会丢失速度与预测器历史，禁止将预测坐标拼成新的训练帧。

## 一手资料

- [VASP Wiki 的 NVE 设置](https://vasp.at/wiki/NVE_ensemble)与[碰撞概率和 REPORT](https://vasp.at/wiki/ANDERSEN_PROB)
- [初速度](https://vasp.at/wiki/TEBEG)、[随机种子](https://vasp.at/wiki/RANDOM_SEED)、[CONTCAR 内容](https://vasp.at/wiki/CONTCAR)
- [OSZICAR 能量项](https://vasp.at/wiki/OSZICAR)

时间和预测器对应关系另由配套的 CO 算例逐帧核实。其他 VASP 构建、文件格式和积分方案需要独立核对。
