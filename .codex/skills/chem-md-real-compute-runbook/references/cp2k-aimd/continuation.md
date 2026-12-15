# CP2K 离子续算的最小状态

使用 cp2k_aimd_resume_prepare 从已成功结束、已回收且逐帧核实的 Slurm 父任务准备新输入。记录 parent_task_id、parent_analysis_id、末帧 ID、检查点及输入输出的 SHA-256。仅填 additional_steps 作为增量，原始方法、基组、势、步长、晶胞与系综保持不变。时间步 Δt 下，第 n 步应在 nΔt。若检查点结束于第 n 步，再算 m 步，子段当前支持的 CP2K 8.2 输出从 n+1 到 n+m。

检查 chem_compute-1.restart 的完整精度坐标、晶胞与原子顺序，按相同顺序保留三分量速度和计数器。全局 CSVR 需同时恢复热浴能量和随机数流。只给相同的种子会重新开始随机序列。RNG_INIT 内的井号是记录的一部分，不能按普通注释丢弃。当前仅解析验收过的单个全局随机流格式。

子段 XYZ 不含边界初帧。用 cp2k.out 中初始坐标、动能和恒温器初始能量核对边界，再核对 MD 步号、SCF、坐标、力和 .ener 记录。若文件缺失、哈希改变或多出重复帧，退回父任务核对，不进行重编号、插值或随机补速。电子波函数重新收敛。检查点中的机器路径和内嵌势不作为子任务输入模板。

参照 [MD 计数器](https://manual.cp2k.org/cp2k-8_2-branch/CP2K_INPUT/MOTION/MD.html)、[VELOCITY](https://manual.cp2k.org/cp2k-8_2-branch/CP2K_INPUT/FORCE_EVAL/SUBSYS/VELOCITY.html)、[RNG_INIT](https://manual.cp2k.org/cp2k-8_2-branch/CP2K_INPUT/MOTION/MD/THERMOSTAT/CSVR/RNG_INIT.html) 与 [THERMOSTAT_ENERGY](https://manual.cp2k.org/cp2k-8_2-branch/CP2K_INPUT/MOTION/MD/THERMOSTAT/CSVR/THERMOSTAT_ENERGY.html)。
