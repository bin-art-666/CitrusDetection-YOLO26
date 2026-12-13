# 柑橘目标检测实验 · 源码与四轮结果

## 下载实验结果

[四轮原始结果包](https://github.com/bin-art-666/CitrusDetection-YOLO26/releases/tag/v1.0.0) 包含训练权重、配置快照、曲线和逐图预测。查看[指标汇总](四轮实验结果/01_四轮指标汇总.csv)和[分类明细](四轮实验结果/02_分类指标明细.csv)无需下载大文件。

| 轮次 | 内容 | 下载 | 存放目录 |
| --- | --- | --- | --- |
| 1 | 三种基线、切片预训练和改进组 | [ZIP · 657.8 MB](https://github.com/bin-art-666/CitrusDetection-YOLO26/releases/download/v1.0.0/cloud_6000d_b16_v1_results.zip) | `runs/downloads/cloud_6000d_b16_v1/` |
| 2 | 全量对照与降学习率微调 | [ZIP · 656.7 MB](https://github.com/bin-art-666/CitrusDetection-YOLO26/releases/download/v1.0.0/cloud_6000d_b16_v2_results.zip) | `runs/downloads/cloud_6000d_b16_v2/` |
| 3 | 分阶段调整尺寸与提前采样 | [ZIP · 658.9 MB](https://github.com/bin-art-666/CitrusDetection-YOLO26/releases/download/v1.0.0/cloud_6000d_b16_v3_results.zip) | `runs/downloads/cloud_6000d_b16_v3/` |
| 4 | P2 检测层和整图、切片融合 | [ZIP · 356.2 MB](https://github.com/bin-art-666/CitrusDetection-YOLO26/releases/download/v1.0.0/cloud_6000d_b16_v4_results.zip) | `runs/downloads/cloud_6000d_b16_v4/` |

将下载的 ZIP 原样放入表中目录。每个目录中的 `archive.sha256` 可用于核对文件。离线配对分析只需要第一、四轮。使用第四轮权重时按下文解压。

## 查阅顺序

1. 打开 `四轮实验结果/01_四轮指标汇总.csv`。每行对应一组实验，包含验证集和测试集 mAP50–95、测试集精确率、召回率、F1 和 mAP50。百分数保留两位小数。
2. `四轮实验结果/02_分类指标明细.csv` 分别列出树上果、地面果和整体指标。整体指标按有标注的类别取宏平均，检测数量按类别求和。计数与 F1 使用各组在验证集锁定的阈值。
3. 展开各轮目录，按组名查看测试集对照图、PR 曲线、F1 曲线、混淆矩阵和训练记录。图像和曲线均摘自相应结果包，融合方案只做推理，没有单独的训练曲线。
4. `runs/downloads/` 下的 v1 至 v4 目录各有一份 SHA-256 校验文件，对应上表的原始 ZIP。打开 ZIP 可查阅权重、训练参数、逐图预测和原始指标。前三轮的 `report/` 存放程序导出的指标表和结果图。

汇总表共 19 组。第一轮记录三种基线和三种改进，第二、三轮各列四组新实验，第四轮列五组新方案。复用的原始 m 只在第一轮计一次。第四轮的 `comparison.csv` 另列原始 m 供同表对照。`verified_scores.csv` 中的小目标召回率采用统一阈值 0.25。计数分析采用各组各自的验证阈值。

## 本机离线检查

克隆仓库或解压源码后，在包含 `main.py` 的本目录运行。实验使用 PyTorch 2.8.0 和 Ultralytics 8.4.213。先安装适合设备的 PyTorch 和 torchvision，再安装项目依赖。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py plan --profile local
python scripts/paired_analysis.py
```

以上检查不启动训练。最后一条命令直接读取第一、四轮原始 ZIP，核对 119 张测试图上的计数误差和分尺度命中数，保留原始 ZIP 及目录名即可。

使用已训练模型预测新图时，先将第四轮的 ZIP 解压到所在目录，确保 `runs/downloads/cloud_6000d_b16_v4/plan.json` 存在。将下方路径换成实际图片。

```bash
python scripts/predict_fused.py "image.jpg" --device cpu
```

## 重新训练所需文件

训练后的权重保存在各轮结果 ZIP 中。原始 CitDet 数据集和通用初始权重需另行准备。可从 [CitDet 数据集主页](https://robotic-vision-lab.github.io/citdet/) 获取原始数据。按项目内的分组、划分和切片脚本生成数据，再校验初始权重和数据清单。

```bash
python main.py import-data --source "UTA_CSE_Dataset.zip"
python scripts/prepare_dataset.py
python scripts/tile_dataset.py
python main.py fetch-weights
python main.py check --profile local
```

上面的示例假设数据压缩包位于当前目录。训练入口会严格核对清单版本，切片清单包含生成时的路径。移机重建若触发版本检查，应先比对数据来源、分组、标签与切片文件，再核对清单中记录的原图目录。归档中的云端路径只描述当时的运行环境。

## JupyterLab 运行顺序

从根目录打开 Notebook，每次运行一本。无 CUDA 时默认读取 `config/local.yaml`，只取 8 张训练图、4 张验证图和 4 张测试图。本机输出仅供调试。

1. 依次运行 01、02、03，对比 n、s、m 三种尺寸。
2. 运行 04、05、06，分别测试切片预训练 A、动态采样 B、联合方案 AB。05 末尾可以开启等轮数全量微调对照 `control`。
3. 用 07 汇总同一轮已保存的实验，导出曲线、表格和结果包。训练过程中也可以用 `scripts/live_monitor.ipynb` 查看日志。

每组文件保存在 `runs/reruns/<run>/<组名>/`。训练前查看打印的参数，训练后核对 `config_snapshot.yaml`、`train/results.csv`、`val/threshold.json` 和 `test/metrics.json`。切片预训练 `tile` 是中间阶段，不单独参加整图测试。

## 四轮正式实验

| 轮次 | 主要设置 | 运行入口 |
| --- | --- | --- |
| v1 | 训练 n、s、m 和切片模型，比较 A、B、AB。微调学习率 0.0003 | 01–06 |
| v2 | 复用 v1 权重，增加 control，微调学习率降到 0.0001，前 15 个周期全量训练 | `scripts/round2.py` |
| v3 | A、AB 前 5 个周期用 1664，随后 5 个用 1536，再回到 1280。B、AB 从第 4 个周期开始采样 | `scripts/round2.py` |
| v4 | 比较原始 m、普通微调和 P2，并分别评估整图与切片融合 | `scripts/round4.py` |

**云端默认配置为第三轮。** `config/cloud.yaml` 的 `reuse_from` 指向第一轮。复用需要原训练路径下完整的 `runs/reruns/<源 run>/`。下载的结果包可用于离线分析，不能直接作为续训目录。

- 从头训练时使用新的 `run` 并移除 `reuse_from`。复现某一轮前，从对应结果包的 `ready.json` 获取当时的 `config`。第一轮没有 `tile_finetune_sizes`。
- 第二、三轮共用 Linux 单卡脚本。确认 `config/cloud.yaml` 中的来源和参数后运行 `python scripts/round2.py`，依次执行 control、A、B、AB。
- 第四轮使用 `config/round4.yaml`。确认 `source` 和新 `run` 后，在原 Linux 环境依次运行 `python scripts/round4.py calibrate`、`python scripts/round4.py train`、`python scripts/round4.py evaluate`，最后用 `python scripts/export_round4.py` 打包。
- 继续未完成的训练时保留原路径和配置。若尚未保存完整断点，换一个新的 `run` 启动。不要覆盖已完成的实验。

## 代码位置

| 目录或文件 | 用途 |
| --- | --- |
| `main.py`、`verified_rerun.py` | 命令入口、实验准备、训练、评估和断点检查 |
| `citrus/data.py`、`citrus/profiles.py` | 数据划分、切片和参数校验 |
| `citrus/lab.py`、`citrus/report.py` | Notebook 调用、实验对比与结果导出 |
| `citrus/trainer.py`、`citrus/afss.py` | 训练器和动态采样 |
| `citrus/p2.py`、`citrus/fusion.py` | 小目标检测层与整图、切片预测融合 |
| `citrus/evaluate.py`、`citrus/metrics.py` | 阈值校准、检测指标和曲线 |
| `datasets/`、`models/pretrained/` | 重新训练时另备的数据集与初始权重 |
| `tests/` | 本机单元测试 |
