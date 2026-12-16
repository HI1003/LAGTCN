# LAGTCN

论文 **Hierarchical Electricity Load Forecasting: Multi-Graph Sources** 的公开实现。

[English](README.md) · [数据准备](data_preparation/README.md) · [模型](lagtcn/model.py) · [调和](lagtcn/reconciliation.py)

LAGTCN 在每个层级节点上使用过去 168 小时的负荷，一次预测未来 24 小时。仓库提供
LAGTCN 的图源对照和三种调和方法。

## 运行示例

在仓库根目录使用 Python 3.10。CUDA 12.1 环境可把安装命令中的
`requirements.txt` 换成 `requirements-cuda121.txt`。前向示例和测试使用合成数据。Excel 依赖用于压缩包读取测试。

```bash
conda create -n lagtcn python=3.10 -y
conda activate lagtcn
python -m pip install -r requirements.txt
python -m examples.forward_pass
python -m pip install openpyxl==3.1.5 xlrd==2.0.1 xlwt==1.3.0
python -m unittest discover -s tests -v
```

示例输出应为 `torch.Size([2, 5, 24])`。下文命令也从仓库根目录运行。

## 从原始数据到图表

将 [GEFCom2012 原始压缩包](data_preparation/GEFCom2012_2level/raw/) 放好后，运行以下命令。
程序在新目录内处理数据、训练两种图配置、保存预测，对 H 做三种调和，计算指标并绘制有输入的图表。

```bash
python -m lagtcn.experiment --prepare --graphs H H+S+A+D --smoke --device cpu --output-dir runs/check
```

快速检查只训练一轮，每个分区最多取 8 个预测起点，输出仅用于验证流程。按下节准备好三套数据后，
可用论文选定的图参数训练 11 种配置和 3 个随机种子，共 99 次训练。

```bash
python -m lagtcn.experiment --datasets GEFCom2012_2level GEFCom2017QualifyingMatch_3level GEFCom2017FinalMatch_4level --graphs all --seeds 42 43 44 --output-dir runs/full
```

添加 `--plan-only` 可预览设置，`--tune` 可重做验证集选参，`--resume` 可复用同一计划中完成的任务。
各次训练分别保存权重、预测存档和指标。实验目录下还有运行清单 `runs.csv`、汇总表 `summary/`
和图表 `report/`。[工作流与输入格式](WORKFLOW.md)列出了 6 张图和 2 张表的对应关系。
其他 8 个模型通过本机预测存档或汇总表接入。第一条命令创建空模板，在本机填好后再运行第二条。

```bash
python -m lagtcn.report --templates --output-dir runs/templates
python -m lagtcn.report --inputs runs/templates --output-dir runs/paper --paper
```

## 准备数据

按下表的下载说明，将原始压缩包保存到对应数据集的 `raw/` 目录。运行相应命令或
[使用 Notebook](data_preparation/README.md#outputs-and-checks) 即可生成本地数据。

| 数据集 | 下载说明 | 本地输出 | 层级结构 | 求和矩阵 |
| --- | --- | --- | --- | --- |
| GEFCom2012 | [GEFCom2012.zip](data_preparation/GEFCom2012_2level/raw/) | [processed/](data_preparation/GEFCom2012_2level/processed/) | [2 层](data_preparation/GEFCom2012_2level/hierarchy.csv) | [21 × 20](data_preparation/GEFCom2012_2level/sum_matrix.csv) |
| GEFCom2017 资格赛 | [Data.zip](data_preparation/GEFCom2017QualifyingMatch_3level/raw/) | [processed/](data_preparation/GEFCom2017QualifyingMatch_3level/processed/) | [3 层](data_preparation/GEFCom2017QualifyingMatch_3level/hierarchy.csv) | [15 × 8](data_preparation/GEFCom2017QualifyingMatch_3level/sum_matrix.csv) |
| GEFCom2017 终赛 | [Data.zip](data_preparation/GEFCom2017FinalMatch_4level/raw/) | [processed/](data_preparation/GEFCom2017FinalMatch_4level/processed/) | [4 层](data_preparation/GEFCom2017FinalMatch_4level/hierarchy.csv) | [158 × 141](data_preparation/GEFCom2017FinalMatch_4level/sum_matrix.csv) |

```bash
python -m data_preparation.prepare --dataset GEFCom2012_2level

python -m pip install openpyxl==3.1.5 xlrd==2.0.1
python -m data_preparation.prepare --dataset GEFCom2017QualifyingMatch_3level
python -m data_preparation.prepare --dataset GEFCom2017FinalMatch_4level
```

两个 2017 数据集可以共用一份压缩包，运行时加上 `--raw path/to/Data.zip` 即可。
训练程序自动读取 `data_preparation/<数据集>/processed/`。缺失值处理、区域数据格式和
四层终赛子集 `causal261017` 的说明见[数据准备](data_preparation/README.md)。


## 训练与评估

[数据集配置](lagtcn/settings.py)给出以下默认值。为未启用的图源单独指定阈值、邻居数或相似度时，程序会报错。

| 数据集 | 隐藏宽度 | 学习率 | S 阈值 | A 邻居数 | D 阈值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEFCom2012_2level | 64 | 0.0005 | 0.5 | 16 | 0.6 |
| GEFCom2017QualifyingMatch_3level | 128 | 0.001 | 0.9 | 4 | 0.95 |
| GEFCom2017FinalMatch_4level | 128 | 0.0005 | 0.7 | 96 | 0.5 |

可用图模式为 `I`, `H`, `HG`, `S`, `A`, `D`, `H+S`, `H+A`, `H+D`, `S+A+D`, `H+S+A+D`。
三种子比较使用 42、43、44，分别运行相应配置。

```bash
python -m lagtcn.train --dataset GEFCom2012_2level --graph-mode H --seed 42 --output-dir runs/2012-H-42
python -m lagtcn.train --dataset GEFCom2017QualifyingMatch_3level --graph-mode H+S+A+D --seed 43
python -m lagtcn.train --dataset GEFCom2017FinalMatch_4level --graph-mode H --seed 42
```

- **输入。** 按时间先后划分 80% 训练、10% 验证、10% 测试。全部 24 个目标小时必须位于同一区间，
  输入窗口可以包含前一区间的历史负荷。在训练段上对所有节点的 log(1 + 负荷) 计算全局均值和标准差。
  分块分支对每个节点计算窗口内总体标准差。当它大于 1e-5 时，在输入上加上该窗口的标准化值。
  整窗投影、图输入和末值残差基准仍使用原标准化序列。
- **模型与训练。** 分块长度 24，步长 12，两个更新块，两跳传播，dropout 0.1，物理批大小 128。
  使用 Adam 优化原始负荷尺度的 SmoothL1，最多训练 150 轮，不做梯度裁剪。
  自定义分块时，步长不能使相邻分块之间出现空隙，且必须整除输入长度与分块长度之差。
  验证损失连续 20 轮未改善时早停，
  保留验证损失最低的模型。可通过 `--deterministic` 请求 PyTorch 使用确定性算法。
- **图源。** I 仅有自环，H 连接父子节点，HG 再加入兄弟节点和根到叶的边。
  S 和 D 分别对训练历史和当前输入窗口计算相似度绝对值并按阈值保留边。
  A 从可学习嵌入中选择相似度为正的邻居。用种子 42 分别在单图 S、A、D 上选参，
  最小化验证集全节点、全 24 步的 WAPE，只有完全同分时才比较 sMASE。组合图复用相应参数。
  `--sim-type` 统一设置 S、A、D 的相似度，默认值为 `cosine`。可分别用
  `--static-sim-type`、`--adaptive-sim-type`、`--dynamic-sim-type` 为单个图源指定
  `cosine` 或 `pearson`。
- **另行验证。** 使用 `--validation-only`，按图模式传入 `--static-threshold`、`--adaptive-top-k`
  或 `--dynamic-threshold`。S 和 D 的候选值为 0.5、0.6、0.7、0.8、0.9、0.95、0.99。
  A 的候选值为 0、1、2、4、8、16、32、64、96、128 和 N−1，以总节点数 N 减 1 为上限，截断后去重。

每次运行使用新目录。默认在对应数据集的 `output/` 下按图模式、随机种子、时间戳和唯一运行编号
创建目录，写入 `config.json`、
训练记录、`best_model.pt`、图源门值、`metrics.json` 和验证预测。完整运行还会保存测试集
基础预测 `base_predictions.npz`。

### 加载训练好的模型

```python
from lagtcn import load_checkpoint

model = load_checkpoint("runs/2012-H-42/best_model.pt", device="cpu")
```

加载后模型处于评估模式，已恢复归一化参数、节点层级、图配置及所需的静态邻接矩阵。
输入窗口应按 `model.node_names` 排列并使用训练时的归一化方式，形状为
`[批大小, 节点数, 特征数, 输入时长]`。输出采用原始负荷量纲。旧版仅含权重的文件缺少独立加载所需的信息。

## 调和测试集预测

以下 Bash 命令接续第一个训练示例。验证预测必须来自同一次运行，求和矩阵必须与数据集匹配。

```bash
RUN=runs/2012-H-42
S=data_preparation/GEFCom2012_2level/sum_matrix.csv
python -m lagtcn.reconciliation --method bu --base-archive "$RUN/base_predictions.npz" --sum-matrix "$S" --output "$RUN/bu.npz"
python -m lagtcn.reconciliation --method td_fp --base-archive "$RUN/base_predictions.npz" --sum-matrix "$S" --output "$RUN/td_fp.npz"
python -m lagtcn.reconciliation --method mint_shrink --base-archive "$RUN/base_predictions.npz" --validation-archive "$RUN/validation_predictions.npz" --sum-matrix "$S" --output "$RUN/mint_shrink.npz"
```

BU 将底层负预测截为零。TD-FP 把非负总量直接按底层非负预测的占比分配给各底层节点，
分母为零时均分。MinT-SHR 按每个预测时距单独用验证残差估计 Ledoit–Wolf 协方差，
再求解非负最小二乘。三种方法均用 `y = S b` 重建全部层级。
程序拒绝时间重叠的验证、测试目标。MinT-SHR 要求两份预测存档都包含本版本保存的
数据分区标记、运行编号和求和矩阵。输出文件名必须是新的。每份 NPZ 配有同名 JSON 诊断文件，
使用此版本生成的预测还会得到调和后的精度指标。程序先暂存两个文件，最后发布 NPZ。
请将结果写入支持硬链接的文件系统。

## 查看指标

[评估程序](lagtcn/metrics.py)使用处理后、保留原量纲的负荷 CSV。整体 WAPE 先分别汇总所有预测起点、时距和节点的
绝对误差与目标值的绝对值，再相除。`wape` 为比例，`wape_pct` 为百分数。sMASE 先用各节点训练段
滞后 24 小时的季节朴素预测 MAE 缩放该节点的 MAE，再对节点等权平均。
JSON 还给出分时距和分层结果，层级 0 为根节点。调和权重只用验证数据估计。

评分保留处理后序列中的全部目标。GEFCom2012 在 2008 年 6 月 30 日的补值影响了
3,937 个测试起点中的 41 个。终赛有 1 个补值小时落在验证段，测试段没有补值。
新版数据会在评分结果的 `target_coverage` 中列出受影响的起点数和目标数量。
[补值记录与来源说明](data_preparation/README.md#repair-records-and-scores)列出了统计口径。

[MIT 许可证](LICENSE)
