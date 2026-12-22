# A：共享TabReD数据准备

- 完成时间：2026-12-22T14:43:54.885706+08:00。
- 来源：用户提供的Google Drive文件 `1ipxRrl5rRBrOGnJxjzDHcut0EWb6ZHH7`（`tabm-data.zip`）。
- 文件已经转换为TabM格式；按ZIP成员只读取任务A所需的7个TabReD目录。
- 7个目录已安装到服务器 `paper/data/`，文件总量 3325656900 字节（3.10 GiB）。
- main43可用数据划分：83；现有官方模型配置：327。
- ZIP CRC32和文件SHA256已验证；NumPy结构、标签、元数据及所有样本数/特征数与论文表5一致。
- 完整文件哈希、来源和逐数据集验证结果：`logs/shared_tabred_prepared.json`。

| 数据集 | 训练 | 验证 | 测试 | 数值特征 | 二值特征 | 类别特征 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cooking-time | 227087 | 51251 | 41648 | 186 | 3 | 3 |
| delivery-eta | 279415 | 34174 | 36927 | 221 | 1 | 1 |
| ecom-offers | 109341 | 24261 | 26455 | 113 | 6 | 0 |
| homecredit-default | 267645 | 58018 | 56001 | 612 | 2 | 82 |
| homesite-insurance | 224320 | 20138 | 16295 | 253 | 23 | 23 |
| maps-routing | 160019 | 59975 | 59951 | 984 | 0 | 2 |
| sberbank-housing | 18847 | 4827 | 4647 | 365 | 17 | 10 |

## 自动衔接

原首批7个公开数据集完成后，先补跑ecom-offers和sberbank-housing的MLP/TabM，各15个种子和三份五模型集成。补跑与剩余下载重叠。7份数据齐备且补跑成功后，门禁接续原supervise_a.py，扫描完整可用数据并运行core。

执行脚本：`scripts/fetch_shared_tabred.py --range-install --workers 5 --http-proxy <已授权代理>`；计划门禁：`scripts/wait_shared_tabred.py`。

数据与下载文件保持Git忽略；准备脚本和来源证据纳入下一小时提交批次，GitHub仍每6小时推送。队列仍以2026-12-23 12:00为停止与备份时间。数据准备完成只表示可开始训练。
