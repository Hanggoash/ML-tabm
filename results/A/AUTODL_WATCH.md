# AutoDL：5线程查询、单锁租用、飞书通知

授权范围：仅1张 RTX 4090 或 RTX 4090D，包日1天，总费用不超过¥80，不自动续费、不转按量、不付费扩盘。此前仅4090和逐轮浏览器方案已由最新要求替换。

## 已完成与验证范围

`results/A/scripts/autodl_http_watch.py` 使用Python标准库，不依赖浏览器一直打开或Codex CLI登录。已从当前登录的AutoDL页面实际捕获库存和主机列表请求，并用官方页面加载的JavaScript核实创建订单、支付及到期设置请求。真实只读查询通过；购买请求只做模拟测试，没有用账户资金测试付款。

飞书自定义机器人采用用户提供的webhook及签名密钥。测试消息已获飞书成功响应。通知只包含实例、地区、型号、实际费用、到期时间及状态，不包含AutoDL令牌、SSH密码或签名密钥。飞书通知替代CLI唤醒；它不会自动唤醒Codex会话。远程部署由当前会话读取成功回执后继续处理。

凭据：`paper/local/autodl-watch/auth.json`（AutoDL）和`notify.json`（飞书），权限600；运行目录权限700，Git忽略。凭据不进入传输包。程序拒绝将AutoDL认证头发送到其他域名，也拒绝HTTP重定向。

## 并发与交易流程

```mermaid
flowchart TD
    A[每轮提交6个地区查询] --> B[线程池最多5个查询并发]
    B --> C{4090或4090D余量至少1?}
    C -->|否| A
    C -->|是| D[筛选可租主机]
    D --> E[租用单锁与进程文件锁]
    E --> F[刷新主机 检查现有实例 获取实际报价]
    F --> G[持久化唯一购买意图]
    G --> H[创建包日1天订单]
    H --> I[核对订单型号 镜像 卡数 天数 实付金额]
    I --> J[支付一次]
    J --> K[核实实例 关闭到期转按量 保存回执]
    K --> L[停止其他线程 飞书通知 退出]
    H -->|结果不明确| M[停止新租用 保存状态 等待核实]
    J -->|结果不明确| M
```

六地区是西北B、北京B、重庆A、内蒙B、北京A、佛山。每个地区任务是有限任务，因此第六地区也能进入5线程池。每轮起点间隔约30秒，遇429延迟至少60秒；没有可用卡时不发送重复通知。GPU型号精确匹配，地区型号汇总不代替具体主机检查。

所有下单、支付、实例设置共用一个`threading.Lock`。`fcntl`进程锁覆盖整个监控运行，多个脚本也不能同时购买。发送创建前原子写入状态并fsync；重启遇到购买意图、订单或回执会拒绝再次租用。只有平台明确返回`MachineGpuNumUpdateFailed`且没有实例，才能恢复观察。创建或支付超时不会重发，`reconcile`只查询。

成功创建订单后取消排队查询，其他在途查询只能完成读取。支付成功后等待实例最多120秒，关闭`auto_trans_to_payg`并核对实际状态，写`receipt.json`。飞书发送失败会留下`notification_pending.json`，保留已购买状态，绝不再次购买。

## 使用命令

在仓库根目录运行：

```bash
# 只读检查一轮：不会创建订单或扣费
python3 results/A/scripts/autodl_http_watch.py once

# 验证飞书签名通知；成功后记录当前配置校验值
python3 results/A/scripts/autodl_http_watch.py test-notify

# 按已授权策略持续监控并自动租用一次
python3 results/A/scripts/autodl_http_watch.py run --rent

# 状态与停止（STOP不会释放或删除实例）
python3 results/A/scripts/autodl_http_watch.py status
python3 results/A/scripts/autodl_http_watch.py stop

# 对不明确的购买结果做只读核实；不会重发支付
python3 results/A/scripts/autodl_http_watch.py reconcile

# 重试真实回执或故障的飞书通知；不会购买
python3 results/A/scripts/autodl_http_watch.py notify

# 离线测试，没有任何网络请求或付款
python3 results/A/scripts/check_autodl_http_watch.py
```

后台运行时日志和PID保存在运行目录。电脑需要保持运行并能联网。取消后STOP会保留，程序不会擅自删除STOP、清除购买记录或重新武装。若账号已有实例，启动前阻止新增实例，先核实它是否属于本任务。登录过期、协议/实名要求及不明响应均保留错误，程序不自动接受新协议。

## 核实的接口

|用途|方法与路径|依据|
|---|---|---|
|地区配置|GET `/api/v1/common`|网页响应|
|地区GPU余量|POST `/api/v1/machine/region/gpu_type`|网页请求与真实只读验证|
|普通主机列表|POST `/api/v1/user/machine/list`|网页请求与真实只读验证|
|基础镜像|POST `/api/v1/image/all`|网页响应与真实只读验证|
|实例列表|POST `/api/v1/instance`|真实只读验证|
|实际报价|POST `/api/v1/order/price/preview`|官方6195ee07.js与真实只读验证|
|余额|GET `/api/v1/wallet/balance`|网页响应与真实只读验证|
|创建包日订单|POST `/api/v1/order/instance/create/prepay`|官方509b804f.js、fb96b4e8.js|
|订单详情|GET `/api/v1/order`|官方509b804f.js、9bc387f9.js|
|支付订单|PUT `/api/v1/order/pay`|官方509b804f.js、9bc387f9.js|
|实例详情|GET `/api/v1/instance/detail`|官方509b804f.js、4ecaa9f6.js|
|关闭到期转按量|POST `/api/v1/instance/setting`|官方509b804f.js、4ecaa9f6.js|

价格单位为千分之一元。订单创建与支付是两步，不应把`POST /api/v1/instance`实例列表查询当成创建接口。镜像实际UUID为`base-image-8hkyyugih5`，对应Miniconda/conda3/Python3.10/Ubuntu22.04；启动前重新查询镜像树核对。静态网页接口可能改变；异常响应会停下，源码核实记录及SHA256见`scripts/autodl_api_evidence.json`。本程序没有使用Pro按量接口替代包日接口。

## 实验资源与部署

至少24GiB显存、12核CPU、60GiB内存、50GiB免费数据盘、CUDA驱动支持不低于12.8。首批仅下载7个公开优先数据集，在服务器流式解压选定目录，不保存整个data.tar。无付费扩盘。

50GiB是首批资源规划值。根据14份官方MLP/TabM报告的参数量，7集×2模型×15种子，模型与Adam参数状态按每参数12字节估算约2.74GB；这不是实测完整磁盘占用。环境、数据、预测与其他状态仍需保留空间。Bootstrap启动前检查至少25GiB可用，安装和下载后检查至少10GiB可用；检查失败保留日志。完整43集后续阶段需重新核算，不能据首批估计断言50GiB够全部任务。

传输包：先运行`python3 results/A/scripts/prepare_autodl_bundle.py`，生成`paper/local/autodl-watch/ML-tabm-A.tar.gz`及校验。包内保留A分支Git历史和当前A文件，排除本机环境、数据、运行日志和凭据。上传后运行包内`install.sh`，目标默认`/root/autodl-tmp/ML-tabm`，拒绝覆盖已有目标。

用实际实例提供的连接方式进入服务器，确认没有已有task-a会话或重复训练进程，再启动：

```bash
cd /root/autodl-tmp/ML-tabm
mkdir -p results/A/logs
tmux new-session -d -s task-a 'bash results/A/scripts/autodl_bootstrap.sh > results/A/logs/bootstrap.log 2>&1'
```

Bootstrap安装环境、在服务器下载公开数据、进行GPU预检和california短跑，随后用2个进程跑首批15种子。没有组长提供的sberbank-housing/ecom-offers时先做7集210训练，明确登记两项缺失。只有真实进程与日志确认后，才能报告实验已启动。当前脚本结束状态`rented`只表示租用成功。
