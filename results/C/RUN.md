# C 的实验运行指南

实验设计见仓库根目录 [AGENTS.md](../../AGENTS.md) 第 8 节。除特别说明外，命令都在 `paper/` 下运行。

## 1. 租卡

- 单张 RTX 4090 或 4090 D 即可；CPU 至少 8 核，内存 32 GB 以上，硬盘 30 GB 以上。
- 镜像选 Python 3.10 或 3.11，CUDA 12.1 以上。

预计用时（同一张卡同时跑 4 个进程）：

| 实验 | 训练次数 | 单卡 | 依据 |
| :-- | :-: | :-: | :-- |
| ⑤ ⑥ ⑦ | 1275 | 约 8 h | A 在 4090 D 上 4 进程并发时 TabM 的实测时间 |
| ⑧ | 144 | 约 2 h | 由上述每轮耗时推算，未实测 |
| ⑨（选做） | 864 | 3–6 h | 粗略估计，未实测 |

双卡时间约减半。

## 2. 准备环境和数据

**在本机**打包 9 个数据集，约 200 MB（`dataset/` 指课程目录下的数据文件夹）：

```bash
tar -C dataset/tabm-data -czf c-data.tar.gz churn california house adult diamond otto higgs-small sberbank-housing ecom-offers
```

其中两个 TabReD 数据集来自 Kaggle 竞赛，不要上传到公开位置，用 `scp` 直接传到服务器。

**在服务器上：**

```bash
git clone -b C --single-branch --depth 1 https://github.com/Hanggoash/ML-tabm.git
cd ML-tabm/paper
mkdir -p data
tar -C data -xzf ~/c-data.tar.gz
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r ../results/C/scripts/requirements.txt
```

## 3. 开跑前检查（几分钟）

```bash
python ../results/C/scripts/check_code.py
python bin/course_c.py run --smoke --exp 5 6 7 8 --datasets churn otto sberbank-housing
```

第一条检查模型开关是否符合定义；第二条把各种配置各训练 2 轮，确认数据、显卡和依赖都正常。冒烟测试的输出在 `local/course_c_smoke/`，不影响正式结果，看完可以删掉。

## 4. 正式运行

先开 `tmux`，防止断开连接后训练中止。

**单卡：**

```bash
python bin/course_c.py run --exp 5 6 7
python bin/course_c.py run --exp 8
python bin/course_c.py run --exp 9
```

**双卡：** 两张卡各开一个终端，每个进程只能看到一张卡。

```bash
CUDA_VISIBLE_DEVICES=0 python bin/course_c.py run --exp 5 6 7 --shard 0/2
```

```bash
CUDA_VISIBLE_DEVICES=1 python bin/course_c.py run --exp 5 6 7 --shard 1/2
```

实验 8 分两步：先搜学习率，再用最优学习率补种子。双卡时两边都结束后，要再运行一次 `run --exp 8`，把剩下的种子补齐。

说明：

- 看进度：`python bin/course_c.py plan`。
- 中断后重新运行同一条命令，会跳过已完成的种子。
- 显存或内存不足时减小 `--workers`（默认 4）；显存有余、GPU 占用不高时可以加大。
- 失败的任务会在最后列出，日志在 `local/course_c_logs/`。
- 检查点在每个目录跑完后自动删除以节省硬盘，需要保留时加 `--keep-checkpoints`。
- 多进程并发时 `report.json` 里的 `time` 偏大，不能写进报告（AGENTS.md 第 7.5 节）。

## 5. 保存结果

在服务器上提交并推送（只有配置、`report.json` 和 `DONE` 会入库）：

```bash
git add exp/course/C
git commit -m "[C] exp: <说明>"
git push origin C
```

## 6. 汇总和画图（在本机）

需要 A 的 MLP、TabM 结果作对照。A 的分支还没合入 `main` 时，先在**仓库根目录**运行：

```bash
mkdir -p paper/local/A && git fetch origin A
git archive origin/A paper/exp/course/A/tabm paper/exp/course/A/mlp | tar -x -C paper/local/A --strip-components 4
```

```bash
python ../results/C/scripts/summarize.py
python ../results/C/scripts/plot.py
```

- 没跑完时想先看已完成的部分：`summarize.py --exp 5 --datasets churn,house`。
- 实验 7 会顺便核对环境：C 自己跑的 TabM 与 A 的 TabM 配置、种子都相同，差距应在 1 个标准差以内。差距明显偏大时，先查环境，再下结论。

## 7. 写报告时要说明的几点

- naive、bad、mini 沿用 TabM 的超参数，没有单独调参；论文中每个变体都单独调过。
- ⑥⑦ 默认 5 个种子，0.4 个百分点以内的差距不能当作结论。三种初始化分布和 ⑦ 的 4 个关键配置已补到 15 个种子，结果在 `*_15seeds.csv`；报告中不要把两种种子数的数字放在同一组比较里。其他配置也可以补，例如：
  `python bin/course_c.py run --exp 6 --name sigma=0.1 --n-seeds 15`，汇总时加 `--seeds 15`。
- 挑选最佳初始化只看验证集（`val_improvement_pct`），测试集只用于报告。
- 死神经元是 9 个数据集的平均，论文是 46 个，只比较趋势。
- ⑧ 的 100 轮、300 轮和 6 个学习率是我们缩减后的设置。
