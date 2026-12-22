# A：四组嵌入实验恢复与全量预检修复

2026-12-22 15:37原churn/california/house及adult/diamond两批均正常结束，累计新增150次训练和30份集成。随后全量core被元数据样本数检查拦截，训练尚未启动。问题为原始公开归档的四个划分中，info.json的七个字段与实际数组长度不一致。

为恢复GPU工作，15:41左右启动task-a-core-recovery：otto、higgs-small、sberbank-housing、ecom-offers的MLP†及TabM†mini，8份官方配置、120次训练、24份五模型集成、4组并发。命令：`paper/local/a-blackwell-env/bin/python -u results/A/scripts/run_a.py --phase core --models mlp-piecewiselinear tabm-mini-piecewiselinear --datasets otto higgs-small sberbank-housing ecom-offers --workers 4`。真实四个official_worker已核验，初次GPU实测98%、显存22117MiB；后续五次采样96/99/99/98/99%，中位数99%，显存22125MiB，实例RAM19.33/62GiB。保持原超参数、15种子及DONE复用；该批是main43目标的子集。

task-a-plan已重新启动，等待此批结束后接续全部83个数据划分和327份核心配置，四组持续调度；目前等待的监督进程与健康训练均保留。12:00收尾与费用约束保持。

下载归档SHA256为d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d，1034147840字节，与原下载收据一致。四个划分的53份元数据/数组逐文件匹配归档，未改数组、标签、划分或info.json。差异如下。

| 数据划分 | 字段 | 元数据长度 | 实际数组长度 |
| --- | --- | ---: | ---: |
| classif-cat-medium-0-KDDCup09_upselling | val / test | 461 / 1078 | 459 / 1076 |
| classif-cat-medium-2-KDDCup09_upselling | val / test | 461 / 1078 | 460 / 1077 |
| regression-cat-large-0-nyc-taxi-green-dec-2016 | val / test | 50000 / 50000 | 49999 / 49999 |
| regression-cat-medium-4-Mercedes_Benz_Greener_Manufacturing | test | 885 | 884 |

verified_metadata_a.py生成public_metadata_exceptions.json，仅允许这些固定差异。运行时验证原归档收据和53份文件的SHA256；元数据、数组或收据变化则重新拒绝。标签、特征维度、dtype及其他数据检查保持严格。官方Task.from_dir读取实际Y数组及task_type/score，不依赖这些样本数声明。

修复后全量预检通过：327份官方配置、83个划分，errors为空；见logs/core_metadata_preflight.json。测试check_verified_metadata_a.py在真实NumPy临时数据上覆盖未验证拒绝、原文件通过、数组/元数据改动拒绝、维度错误拒绝、训练集差异拒绝，本机与服务器均通过。里程碑发布测试亦通过，新增修复作为复现依赖随完成里程碑发布。

来源：logs/core_recovery.log、core_recovery_evidence.json、public_metadata_exceptions.json、core_metadata_preflight.json，以及原两批完成日志。正常记录仍每小时细粒度提交、每6小时GitHub里程碑发布；下一次GitHub为2026-12-22 19:48:06 Asia/Shanghai。
