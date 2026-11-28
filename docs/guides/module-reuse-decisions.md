# 已交付模块的开源复用决策

本页连接主计划 §22.5、实施计划 §19.15 与实际交付证据。以 PR #542 的 `b106be1d0dbafd0c6efc776f230a85912cd3bcf4` 为基线，复用 OSS-A/B/C 的固定记录，再接入后续 SLIC、TensorLy、TorchAO、Tent、OpenOOD 与三份独立审计。当前验收只运行 CPU 合成检查。原有有限真实验证、GPU 测试与负结果按其提交和范围引用。

## 查找模块与决策

在授权 LXC 从干净候选运行下面的命令。矩阵随提交绑定，便于从台账 ID 追到实际入口、报告、覆盖说明和上游文件许可。

```bash
python -B scripts/audit_oss_reuse_matrix.py --expected-commit <candidate-sha> > /path/outside-checkout/reuse-matrix.json
```

- `ledger` 覆盖 [交付台账](../architecture/current-status.json) 的所有条目，保留历史状态、原报告、未完成项与证据文字。项目代码或测试在报告中点名时标为报告引用。其余用索引入口，并显示映射依据。
- `navigation` 对照 [模块索引](../architecture/module-map.json) 的模块和实验门禁，列路径和未解析引用；`prospective` 记录该索引仍列为研究候选的条目。
- `families` 和 `work_packages` 连接两份计划的 26 个研究职责、WP01–WP12 与项目入口、测试及真实验证边界。每份来源按固定版本保留，不合并不同许可或执行范围。
- `source_evidence` 保留原论文关联、固定 Git 版本、已核文件、许可证、落实范围和证据出处。报告提及真实／合成是查找线索，原报告决定该证据的完成状态和权限。测试文件命名也只用于导航。

[已有 OSS-A 逐条映射](../references/oss-a-module-crosswalk.json) · [OSS-B 固定来源](../references/oss-b-source-review.json) · [OSS-C 收尾证据](../references/oss-c-source-closeout.json) · [后续来源和审计绑定](../references/oss-reuse-evidence-20261128.json)

## 复用决定

| 项目范围 | 决定和限制 |
| --- | --- |
| C0／C1，WP01–03 | 保留原预算、空间隔离、曝光和恢复。直接使用已验的 SLIC 硬归属 API；第二固定版本只在已验 SLIC 范围内可选。DomainBed 为协议参照，CurBench 许可未确认。 |
| M3–M8／E3，WP04、WP06、WP08 | 保留区域残差、固定支持、方向消息和三头。PyG 算术通过固定微测但没有通过配对轨迹。MiTA 仅保留专家归一化对照；作者 MoBA 借用版本及例程 GPU 运行未确认。 |
| M1／M2／E1，WP05 | VCA 和观测绑定保留。DOFA 的位置编码可用于单位核对。动态 patch 承担独立职责，实际 valid-band 对齐和缺失回退由项目保持。 |
| E2／M7，WP07 | timm 固定注意力叶子用于研究比较；逐通道权重、BN 及空间形状不匹配当前共享权重和图路径。保留原 CNN 与图尺度逻辑。 |
| E4a／E4b／E4c，WP03、WP05、WP09 | 保留数据角色、阈值和在线恢复。可选 Tent 熵与 OpenOOD 离线打分，只引用各自已验证文件，OpenOOD 的借用通信文件排除。 |
| MON／MASK／LR／PTQ／QAT／TQ，WP10 | Torch-Pruning 为可选依赖图审计工具；张量域变化和误剪保持失败。TensorLy 核心仅用于离线 SVD；TensorLy-Torch 的 CP/Tucker/TT 属不同结构。TorchAO 兼容版只作仿射算术参照；链接 oneDNN 可按冻结 CPU 合同使用。完整 FP32 维持默认。 |
| DY／E0／WP12，WP11–12 | 保留原轻重调度、完整成本和标签权限。TorchMetrics 为固定 CPU 计数参照，Zero-Time-Waste 路由的结构及成本口径不同。 |

许可未确认、无登记候选、仅核源码、已测不兼容和可选工程对照分开记录。保留 BRECQ、HGNN 等参考记录。登记候选中尚未运行的项目缺少同职责、许可或固定环境准入，当前未发现值得再做一次同条件适配的候选。

## 近期三个独立审计入口

- [Torch-Pruning 终端融合依赖](../../scripts/audit_wp10_fusion_dependency.py) · [专项测试](../../tests/test_oss_a_fusion_dependency.py)
- [MiTA 区域归一化](../../scripts/audit_wp08_mita_region.py) · [合成专项](../../tests/test_oss_a_mita_region.py)
- [timm 尺度选择与 DOFA 波长](../../scripts/audit_oss_a_scale_wavelength.py) · [WP07 原生回归](../../tests/test_conditional_multiscale.py)

候选保留三个原提交和已接纳文件的 Git blob 身份。[来源绑定](../references/oss-reuse-evidence-20261128.json) 记录原工件 SHA-256 与测试边界。MiTA 的窗口计时和历史真实冻结开发重放不由本包重复执行。

`scripts/audit_oss_optional_absence.py` 在 CPU 隔离进程中拦截可选上游包导入，验证主干、原生冻结推理、轻重路径和公开命令入口。完整复跑与恢复记录见外部交付归档。

## 保留的真实验证范围

三景的逐带物理校准与原始删带对应尚未绑定冻结发布件。全容量原生、匹配区域支持和跨场景逐类保护沿用原有已登记实验及负结果。量化、剪枝和动态推理的成本结论限于已测试设备、校准和运行窗口。独立传感器、盲确认和 query 按原数据权限执行。任何新的默认替换都需要在原协议下完成配对模型种子、逐类／小类保护、恢复和独立确认。
