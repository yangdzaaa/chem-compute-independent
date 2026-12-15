# 周期电子结构输出的诊断与验收

先辨认任务类型和最后一次实际运行，再逐项决定能交付哪些量。下列行号从 1 开始，按归档成员解压后的文本计算。@meta 可在独立索引中核对成员名和哈希。原始 OUTCAR、aiida.out、Si_bulk8.out 的逐行验证需要完整库。上游测试样例用于复查判据，不是本次新跑的计算。

## VR01 · OUTCAR 写着达到 EDIFF，为什么仍要拒绝这次单点？

检索词：VASP 有没有收敛 如何判断收敛 假收敛 aborting loop because EDIFF is reached NELM SCF 达到上限 电子不收敛 迭代 残差

`case:vasp-c137f6d11246fed4f429@meta` 的 OUTCAR 第 482–483 行是 NELM=8、EDIFF=10⁻⁶ eV。第 1388 行已到第 8 次电子迭代。第 1401 行的能量变化为 +0.004829009 eV，括号内二阶估计 −0.001451214 eV。第一项绝对值约为阈值的 4829 倍。第 2874 行却有 EDIFF 停止文本，第 2979 行还有计时页。

**处置。** 将该步标为停止信息与数值冲突，保留能量用于排查。用 OSZICAR 的 dE、d eps 和 OUTCAR 同一步记录核对；不要直接把任意括号值当成 d eps。VASP 对常规电子自洽要求总自由能变化和能带能量变化都达标，EDIFF=0 则是固定步数。依据 `method:VASP.EDIFF@0`、[EDIFF](https://vasp.at/wiki/index.php/EDIFF)。

若恰好在 NELM 步同时达标，不能只凭触顶判失败。对照 `case:vasp-ad8792afdc1bd73d1bd5@meta` 第 1605 行，末步第一项约 7.00×10⁻⁷ eV，低于阈值。它仍需查另一项、其后报错及文件完整性。两例都不能用目录名代替证据。

## VR02 · 残差缓慢下降和正负振荡要怎样分开处理？

检索词：BRMIX charge sloshing AMIX BMIX IMIX Kerker ALGO NELMDL 金属薄膜 电荷振荡

冻结最后一个可靠几何，在每个离子步内分别列 dE、d eps、rms(c)、磁矩和占据。开头延迟混合阶段与真正自洽段分开，确认是否读到不匹配的重启文件。依据 `method:VASP.NELMDL@0`、`method:VASP.NELM@0`。

- 持续下降但末步略超限时，用同设定延长上限作最小对照。若对数残差近似每 5 步下降一半、还差 16 倍，线性外推约需 20 步。这只是预算估计，后续平台会使它失效。
- 若电荷残差反复反弹，先排除异常短接触、占据跳变和磁序切换。对长晶胞的小 G 振荡检查实际混合器。Kerker 通道的更新因子为 A·G²/(G²+B²)，G=B 时只有 A/2，G=B/3 时为 A/10。相同 A 下增大 B 对长波抑制更强，也可能使真实小 G 响应过慢。该式不能直接解释所有 Broyden 历史更新。见 `method:VASP.IMIX@0`、`method:VASP.BMIX@0`。
- 若电荷已稳、局域磁矩交替翻转，另做磁初态和自旋混合对照。若混合介电谱很宽，均值接近 1 仍有难收敛模式。依据 `method:VASP.AMIX@0`。一次只改影响最大的因素，用相同几何和相同目标量比较。

## VR03 · EDIFFG 为正、为负和达到 NSW，怎样验收受约束弛豫？

检索词：力阈值 EDIFFG NSW ISIF Selective dynamics 受约束弛豫 几何未收敛

先查电子步，再查生效的离子判据。EDIFFG>0 检查相邻离子步能量变化，<0 检查力模，=0 按步数停止。该判据不用于 MD。参见 `method:VASP.EDIFFG@0` 和 [EDIFFG](https://vasp.at/wiki/index.php/EDIFFG)。对变胞任务还要检查所放开的应变方向与应力。

**能量判据例。** `case:vasp-6f0e137dc76c552581e4@meta` 第 493–496 行为 +0.05 eV、NSW=5、IBRION=1。第 9172 与 11115 行 TOTEN 为 −8.48347235 与 −10.53731840 eV，两步绝对差 2.05384605 eV。末次电子停止和计时记录不能补足结构收敛。先确认最后几何合理，再决定是否从该几何继续。

**取值陷阱。** 这份日志一共有 53 行自由能 TOTEN，只有 5 个完整的 `FREE ENERGIE OF THE ION-ELECTRON SYSTEM` 汇总段。直接取最后两行 TOTEN 会算出 0 eV，给出相反结论。对这类输出按汇总段取数，再核对几何序号。遇到续算或拼接输出先分段。

**力判据例。** 自由原子的力分量 (0.018, 0.018, 0) eV/Å，每项均小于 0.02，模却为 0.02546。全自由时仍超限。约束时按实际自由子空间复核，另报固定层反力。斜晶胞的选择性标记涉及直接晶格方向，不能把固定某个分数坐标误解成删除同序号笛卡尔分量。自由集合为空时无从给出“最大自由力为零”的结论。

## VR04 · 力在降低，总能却突跳数百 eV，能沿用最后结构吗？

检索词：POTIM IBRION=1 优化发散 能量跳变 力下降 历史 Hessian 截断输出

实读 `case:custodian-4ad54560cbcf96f15658@meta`。第 313、320 行显示拟牛顿和 POTIM=0.1406。三个完整力块标题在 10843、18431、25517 行。逐行对 48 个原子的后三列求欧氏模，未扣约束的最大值依次约为 1.903、1.590、0.576 eV/Å，对应编号 16、15、1。第 10903、18491、25577 行自由能依次为 −283.71958、−284.41222、+83.57966 eV。第三步跳升 367.99188 eV，后面只有部分第 4 步。

先隔离第 3 步，从第 2、3 步各取一份完整几何做静态对照。用最小镜像检查最大位移、最近邻和原子映射，再看电子态、磁矩、占据以及是否同一能量列。若静态也跳变，优先解释几何或电子分支。若静态恢复，改用干净重启与原历史作对照。仅在证实离子步过大时再减步长或重新估计曲率。

`method:VASP.POTIM@0`、`method:VASP.NFREE@0` 解释了拟牛顿步长与历史的作用。这里 POTIM 不是 MD 的飞秒。上述片段不能单独证明根因，也不能证明后续第 4 步成功。

## VR05 · 计时页、NaN 和零力同时出现，能否拿来训练力场？

检索词：TOTAL-FORCE NaN HSE 能带 零力 无效标签 训练集 污染 静态

快照 73 的 335 条可用 VASP case 按归档成员逐条扫描，194 条同时含电子 EDIFF 停止文本和计时页、没有结构停止文本。其中包括静态任务。该数字描述测试样例标记组合，不能解释为失败率。按 TOTAL-FORCE 标题后连续六列数值行读取力，找到一个含六个 NaN 分量的样例。

该例为 `case:atomate-1f8889256583532d661d@meta`。第 20 行输入回显 IBRION=2，实际参数第 1036–1038 行却为 NSW=0、IBRION=−1。第 4899 行电子停止，4936 行外压非有限，4963–4964 行两个 Si 的六个力分量全是 NaN，5019 行有计时。对照 `case:atomate-bb79eab0cb1abae6e839@meta` 和 `case:atomate-52c27f5dd18c70b4bfd5@meta`，对应 POSCAR 内容相同，均匀路径与静态输出中的打印零力也不能补给线性路径。

**交付判断。** 隔离力和应力字段；单独核对能带是否适用。力训练需要相同目标理论下每个结构自己的自洽力、有效原子映射与完整方向。禁止把 NaN 填零、借用相邻帧或因目录叫 static 就当成优化完成。

## VR06 · FFT 混叠警告与 total drift，该用哪个判断力可信度？

检索词：aliasing errors NGX NGXF FFT wrap-around total drift 力漂移 网格

`case:custodian-9ba9c7095e130a04fcf8@meta` 第 423 行粗网格首维为 32，第 438 行 PREC 显示 Accurate，第 718 行仍建议 NGX 到 34。第 282374 行 total drift 三项打印零，第 282398 行最大力约 0.27531 eV/Å。两条线索并不冲突。相反方向的误差在整体合力中可以抵消，局域力仍可能有偏差；非零最大力也可能来自真实几何。

**做一组固定几何的对照。** 先核实粗、细网格各自的输出区块，不能把局部 FFT 分配尺寸当成整个晶胞。固定 PAW、ENCUT、k 网格、占据与投影，只处理混叠提示的相关方向并复查实际网格。再单独细化增强电荷网格，检查吸附物与邻近原子的力向量差、应力和能量差。见 `method:VASP.NGX@0`、`method:VASP.NGXF@0`。此例的 34 不可迁移成其他体系的设置。

在 `case:custodian-baa8a2f211da5890f9a5@meta` 第 9294 行，漂移向量 (−0.001594, 0.000508, 0.003058) 的模约 0.00349 eV/Å。不要用它直接代替最大自由原子力，或将单帧力漂移说成随时间的总能漂移。

## VR07 · 两个 NPT 输入相同，为什么一个体积完全不动？

检索词：MDALGO=3 PMASS ISIF=3 Langevin gamma NPT EKIN_LAT 编译 tbdyn 恒压

比较 `case:custodian-3f04cb6e9b8a9db5a3aa@meta` 与 `case:custodian-c6061afc24c149eb8186@meta` 的同目录 INCAR。两份文本逐行相同，均为 IBRION=0、ISIF=3、MDALGO=3、PMASS=10、NSW=10、POTIM=2 fs，且由 1 K 向 400 K 升温。两个 OUTCAR 首行显示同版号、不同构建日期。

- 第一份从第 498 到第 9335 行的 11 个 volume of cell 读数均为 1752.71 Å³，9561 行晶格动能打印零。
- 第二份从第 498 到第 9766 行由 1752.71 变为 1765.31 Å³，增幅约 0.719%，9993 行晶格动能 0.009222 eV。

若程序是否支持晶格运动存疑，核对构建功能、执行文件身份、实际恒温器、晶格摩擦和晶胞历史。按 `method:VASP.MDALGO@0`、`method:VASP.PMASS@0` 和 [PMASS 说明](https://vasp.at/wiki/index.php/PMASS) 追查，再做同起点短对照。只有体积不动也可能是输出精度、强阻尼或时间过短。两份都是 20 fs 的升温例，无从确认平衡密度或把差异唯一归因于编译开关。

## VR08 · Bader 电荷正负怎样定，为什么总数对了仍不够？

检索词：Bader 电荷 电荷转移 CHGCAR AECCAR0 AECCAR2 LAECHG LCHARG ACF.dat ZVAL 价电子 净电荷

明确两个角色。常用 PAW 方案用重建芯密度与自洽价密度的和 AECCAR0+AECCAR2 确定分区，用对应几何的 CHGCAR 价密度积分。先看文件输出方式和同源性；LAECHG 关联全电子重建，LCHARG 控制价密度输出，HDF5 模式可能改变落盘位置。对照 `method:VASP.LAECHG@0`、`method:VASP.LCHARG@0` 和 [CHGCAR](https://vasp.at/wiki/index.php/CHGCAR)。

若 ACF 的 CHARGE 列是价电子布居 Nᵢ，以失电子为正定义 qᵢ/e = ZVALᵢ − Nᵢ。ZVAL 按实际势和物种顺序取，不能用原子序数替代。假设某位点 ZVAL=6，积分有 6.42 个价电子，则 q=−0.42e。若用的就是全电子被积分场，需要换参照。见 `method:VASP.ZVAL@0`。

把每个原子的坐标映射回输入序号，合计原子盆和可能的真空电荷，与全网格积分和 NELECT 核账。交换两同元素位点会维持总和，却颠倒归属。改变细网格，逐位点复核 Δq 和小盆。分区电荷不直接等于形式氧化态，方法敏感性可参照 `paper:PMC10154537@25`。

## VR09 · 差分电荷等值面很漂亮，积分为什么不为零？

检索词：CHGDIFF Δρ 电荷密度差 电子转移 冻结片段 积分 网格 面平均

给成键重排定义正号为电子数密度增加。Δn = n_AB − n_A − n_B。A、B 采用复合物中的冻结位置和相同晶胞、原点、网格、势与方法，各自注明电荷和自旋。用各自完全弛豫的孤立几何会混入形变。先逐份用全网格核对电子数，区分 CHGCAR 的总密度块、磁化块和增强占据。见 `method:VASP.NGXF@0`、`method:VASP.LCHARG@0` 和 [CHGCAR 数据结构](https://vasp.at/wiki/index.php/CHGCAR)。

若已经是 e/Å³，积分为 Ω·ΣΔn/Ngrid。若读的是带体积缩放的原始数组，先核实解析器的归一化，不能把体积乘两次。期望值是 N_AB−N_A−N_B。例中 141、100、40 对应 +1e；强制减去常数让总积分为零会抹去与电子库交换的物理量。

对平面平均 Δn̄(z)，累积转移量为截面积乘以到指定切面的积分。若软件给的是平面积分而非平均，不能再乘面积。正负等值面只描述局部符号；在同一平面选择和相同网格下复算，改变分界位置给出敏感性。即使积分正确，也要排查半个网格的原点错位和片段原子映射。

## VR10 · 增加 NEDOS 后出现窄峰，能把它认作表面态吗？

检索词：DOSCAR NEDOS EMIN EMAX PROCAR LORBIT 投影 带边 表面态

把能量采样、布里渊区积分和投影拆开。EMIN 到 EMAX 跨度 20 eV，约 2000 个采样点对应约 10 meV 的显示网格。只加密 NEDOS 能细化曲线，不能创造新 k 点。先固定展宽和网格范围，比不同 k 网格的积分谱重与峰位，再在足够密的网格上改展宽。见 `method:VASP.NEDOS@0`、`method:VASP.EMIN@0`。

由 PROCAR 找到具体 k、能带、自旋和原子权重。表面层与中间层的原子数不同时先按可比单元归一，查看随层厚变化是否仍局域在表面。若两面等价，薄板两侧耦合会使近简并态分裂。比较加厚后的分裂及实空间分布。不同投影方案下的绝对权重不能当作同一基组下的概率，权重和缺失也可能来自间隙区。依据 `manual:procar@0`、`method:VASP.LORBIT@0`。

如要判断带隙闭合，检查实际占据和全网格带边。只看设 E_F=0 后的展宽尾巴或高对称线，不足以支持金属化结论。

## VR11 · 加核后慢了或内存溢出，怎样设计并行对照？

检索词：KPAR NCORE NBANDS MPI FFT OOM 内存 并行效率

普通 CPU 纯 MPI、单图像且没有其他算法分组时，KPAR 划分 k 组，每组可用进程数为总 MPI 数/KPAR。每条带再由 NCORE 个进程协作。64 个进程、KPAR=4、NCORE=4，给出每 k 组 16 个进程和 4 个带组。若只有两个不可约 k 点，四个 k 组无法都得到有效工作。见 `method:VASP.KPAR@0`、`method:VASP.NCORE@0` 和 [KPAR](https://vasp.at/wiki/index.php/KPAR)。

先识别峰值发生在波函数分配、电子迭代、交换还是后处理。对相同几何和精度按一次一项试验，记录生效 NBANDS、实际 k 数、线程、节点内存峰值与每个完整电子步时间。若为了适应带组数自动补齐了空带，报告增加的工作量。首步包含读入和初始化，不能只据首步评估。CPU 分组经验不能直接给 GPU 或线程混合构建套用。

带数要覆盖占据空间并保留所需空带。不能只为免 OOM 删去目标跃迁需要的高能带。若需要缩小试验，先缩短步数或缩小独立测试范围，明确它没有验证生产规模峰值。依据 `method:VASP.NBANDS@0`。

## VR12 · Quantum ESPRESSO 打印 JOB DONE，如何区分四种结果？

检索词：QE pw.x JOB DONE relax vc-relax BFGS convergence NOT achieved nstep final scf

先按任务段找打印顺序，再决定是否需要换计算策略。下面四份来自 PW 解析测试，均能看到 JOB DONE。

| 记录 | 决定性行号 | 可以保留和需要补做的事 |
|---|---|---|
| `case:qe-84e71e10df0a8a772584@meta` | 714 行两次迭代后电子未收敛，783 行结束 | 先在固定几何上排查电子步，单独增加离子步数无效 |
| `case:qe-98d353bb6cd3cbcc31e6@meta` | 367 行电子收敛，392 行总力 0.229275，403 行达到最大步数，485 行结束 | 保留中间构型，检查是否允许继续几何优化 |
| `case:qe-cfadbb06cf44eae126b3@meta` | 1459 行 BFGS 收敛，1481 行开始终态复算，2161 行五步后电子失败，2226 行结束 | 留下候选晶胞和几何，最终能量与应力待重新自洽 |
| `case:qe-879e2c7280110ed3c52b@meta` | 804 行打印零总力，808 行 1 次自洽、0 次 BFGS 更新即收敛，890 行结束 | 初始结构可能已经达标，检查约束和实际阈值后按当前自由度报告 |

反验文件名也很有用。`case:qe-652f0e59910ba7656b66@meta` 的目录名有 failed，第 1492 行却有 BFGS 收敛，1518 行开始最终自洽，2272 行也有电子收敛。必须继续查是否有其他失败条件，不能用名称覆盖实际段落。

## VR13 · QE 输出里横向力有 0.036，梯度误差却只有 5.3×10⁻⁵，哪个错了？

检索词：PWscf if_pos ATOMIC_POSITIONS force Ry/Bohr 固定坐标 零步收敛 受限梯度

取 `case:qe-48374567102f2b25b22f@meta`。第 268 行注明力单位为 Ry/au，270–271 行列出两个 Si 的力。第二个 Si 的 x 分量 0.03561845，z 分量 −0.00005349。第 370–371 行坐标后的自由度为 (0,0,0)、(0,0,1)。只有第二个原子的 z 方向可动。投影后梯度模约 5.35×10⁻⁵ Ry/Bohr，与第 359 行读数吻合。打印的大 x 分量在约束方向。

按 1 Ry/Bohr ≈ 25.711 eV/Å 换算，自由分量约 0.00138 eV/Å，而受限的 x 分量约 0.916 eV/Å。第 362 行力限 0.001 Ry/Bohr 对应约 0.0257 eV/Å。可以报告受限几何满足此判据。若目标是无约束平衡或缺陷重排，需要解除相应约束再验证，不能把受限方向的力删掉当成零。

PW 的 forc_conv_thr 和 etot_conv_thr 分别针对力分量与能量变化，另有电子 conv_thr。转移到 VASP 的向量模判据时需重新计算逐原子模；同一个数值并不等价。见 [PW 输入说明](https://www.quantum-espresso.org/Doc/INPUT_PW.html) 与 [POSCAR 直接坐标约束](https://vasp.at/wiki/index.php/POSCAR)。

## VR14 · CP2K 两个截断能怎么收敛，为什么 30 到 40 Ry 的平台不可靠？

检索词：CP2K Quickstep CUTOFF REL_CUTOFF MGRID MAX_SCF 1 硅 网格假平台

CUTOFF 限定最细积分网格，REL_CUTOFF 影响不同 Gaussian 乘积落在哪一级。只提高前者，若重要分量仍分配到粗网格，就可能看似不再变化。两者与轨道基组误差要分开。见 `manual:D09-598bc0350cb206d2bb70@0`、`manual:D09-779b1f60584215affb20@1`。

**复查 Si_bulk8。** 库内 converging_grid 的 20 份输出对应两次单因素扫描。固定 CUTOFF=250 Ry，查输入 12、13、21 行和输出 488、521、541 行。末列是最细网格上的计数。

| REL_CUTOFF (Ry) | 能量 (Ha/胞，显示到小数点后 10 位) | 计数 | 输出 |
|---|---:|---:|---|
| 30 | −32.3805115576 | 0 | `case:cp2k_examples-71c586487b57d29679f2@meta` |
| 40 | −32.3805116025 | 56 | `case:cp2k_examples-82e5995150d0c5cb9183@meta` |
| 50 | −32.3804555002 | 264 | `case:cp2k_examples-8bcafa8cb753c79f97a0@meta` |

相邻能差绝对值按未舍入数算，先是 0.00122 meV/胞，接着变成 1.527 meV/胞。只看第一对就会错判 0.1 meV/胞这一示例容差已达标。检查分配跳变并多取一档，必要时回头交叉测试两个截止值。

20 份输入均设 MAX_SCF=1，20 份输出均有 SCF run NOT converged。教程有意用单次评估筛积分网格，见 `manual:D09-779b1f60584215affb20@2` 和 [CP2K 网格教程](https://manual.cp2k.org/trunk/methods/dft/cutoff.html)。选定候选后恢复真实电子收敛，在代表性结构复核相对能、力及变胞时的应力。不能拿表中总能直接做形成能。

## VR15 · CP2K 给了最后一个 ENERGY，如何判断几何与最终单点是否都能用？

检索词：CP2K GEO_OPT OPT MAX_DR RMS_DR MAX_FORCE RMS_FORCE SCF run NOT converged PROGRAM ENDED

`case:cp2k-d5bae1535681f397ba6d@meta` 的第 1355–1370 行分别检查最大位移、均方根位移、最大梯度、均方根梯度。把读数除以各自阈值，约得 0.115、0.122、0.162 和 0.086。都低于 1，1374 行几何优化完成，1422 行还有最终 SCF 的 9 步收敛，1488 行才是末次能量。第 1535 行加速内核提示应单独评估性能影响。参见 `manual:D09-1db0e94e585567faa2ae@0`、[GEO_OPT 条件](https://manual.cp2k.org/trunk/CP2K_INPUT/MOTION/GEO_OPT.html)。

反例 `case:cp2k-227c26ceb2a681a77f33@meta` 只有 41 行，含人为构造的回归测试警告及末行能量。可测试解析器读字段，缺少完整任务与优化结束依据。另见 VR14 的单步网格扫描，即便有结束页和能量也须说明电子态用途。EPS_SCF 是电子精度目标，MAX_SCF 是迭代上限。见 `manual:D09-dfb669497a458e8598ab@0`、`manual:D09-dfb669497a458e8598ab@1`。若最后几何与终算坐标不对应，保留分段结果，不能拼成一条带力和能量的训练记录。

## VR16 · CP2K 把 SCF 失败改成警告，增加步数或修改 EPS_DIIS 能恢复精度吗？

检索词：IGNORE_CONVERGENCE_FAILURE EPS_SCF MAX_SCF EPS_DIIS EPS_EIGVAL ADDED_MOS 线性相关 SCF 不收敛

把迭代预算、合格条件和失败后的动作分开。`method:CP2K.FORCE_EVAL.DFT.SCF.MAX_SCF@0` 限制步数，`method:CP2K.FORCE_EVAL.DFT.SCF.EPS_SCF@0` 定义精度目标。`method:CP2K.FORCE_EVAL.DFT.SCF.IGNORE_CONVERGENCE_FAILURE@0` 设为真只会让程序以警告继续。使用过未收敛电子力的几何步要单独标记。用最后可信几何和原目标精度复核，再决定从哪一步续算。

- 残差平稳下降、在上限附近仍有改进时，先只增加循环预算，比较固定几何的最终残差和力。若振荡或停在平台，列出振荡周期内占据和自旋变化。`method:CP2K.FORCE_EVAL.DFT.SCF.EPS_DIIS@0` 控制何时切换到 DIIS，手册还注明 OT/DIIS 默认不切换。改变切换点后仍按原目标验收。
- 怀疑空轨道不足时，查每个自旋通道的占据尾部。`method:CP2K.FORCE_EVAL.DFT.SCF.ADDED_MOS@0` 按自旋计，−1 会加入全部可用轨道。先确认求解方法支持相应占据处理，逐档比较最高轨道占据、能差、力和内存。
- 若问题来自重叠矩阵 S 的极小本征值，`method:CP2K.FORCE_EVAL.DFT.SCF.EPS_EIGVAL@0` 会舍去相应基函数组合。正交化会把该方向按 1/√λ 放大。例如 λ=10⁻⁸ 对应放大 10⁴ 倍。先查重复原子、过近周期像和过完备基组，再比较调整前后保留的秩、相对能和力。收敛更快不足以证明删掉的方向无影响。

完整选项上下文见 `manual:D09-dfb669497a458e8598ab@0`、`manual:D09-dfb669497a458e8598ab@1`。VR14 中有意限制为一步的网格试验可用来检查过滤逻辑。

## VR17 · 手册把 MAX_SCF 写成 50 又写 200，复现时应该用哪一个？

检索词：CP2K MAX_SCF EPS_SCF Usage Lone keyword 默认值 参数速查 示例 输入回显

看清同一段的每一列。`manual:D09-dfb669497a458e8598ab@1` 中 MAX_SCF 的整数声明给出 50，Usage 演示 200。`manual:D09-dfb669497a458e8598ab@0` 中 EPS_SCF 的实数声明给出 1×10⁻⁵，Usage 演示 1×10⁻⁶。把两个示例一起抄进输入，会同时把循环预算上限扩大四倍、把目标数值降至十分之一。墙钟时间不必按相同比例增长，实际步数还依赖初猜和收敛行为。参数作用分别见 `method:CP2K.FORCE_EVAL.DFT.SCF.MAX_SCF@0`、`method:CP2K.FORCE_EVAL.DFT.SCF.EPS_SCF@0`。

逻辑开关还有第三种情况。同一手册把 IGNORE_CONVERGENCE_FAILURE 写为 logical = F，另列 Lone keyword 为 T。省略该行与保留无值关键词会产生相反行为。`method:CP2K.FORCE_EVAL.DFT.SCF.IGNORE_CONVERGENCE_FAILURE@0` 说明了对失败处理的影响。生成输入时检查空值序列化，区分省略、显式假和裸关键词。

**还原一次计算。** 按程序版本、完整节路径、调用时输入和输出回显依次核对。在独立包运行 `python3 -B guide.py --parameter MAX_SCF`，先确认命中的是 FORCE_EVAL.DFT.SCF 本节，排除同名的其他节及 MAX_SCF_HISTORY。只有手册时标明“快照中的声明”，没有运行记录就保留“实际值未知”。若比较精度，先固定步数预算只改目标，再处理打到上限的样本，见 VR16。
