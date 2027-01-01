# fMRI-CLIP-MAE

本项目使用 NSD 的 fMRI 响应，在候选库中检索被试看过的图片，并结合真实可见图块补全被遮挡的区域。两项任务共享一个 512 维脑编码器。G3 先做 CLIP 检索预热，再逐步加入 MAE 补全损失。预热仅传递参数，推理时两个分支并行。

```text
fMRI → BrainMLP ┬→ 归一化检索向量 → 与候选图像的 CLIP 特征比较
                └→ AdaLN 调制 → MAE 解码器 → 预测缺失图块
                                   ↑
              可见图块 → 冻结的 MAE 图像编码器
```

## 实验结果

下表来自已有的 75% 训练实验。每名被试独立训练，随机种子为 42、43、44。每行是六次运行的等权均值，各次在 1,000 张候选图上检索。PSNR 单位为 dB，只计算遮挡位置。

| 方案 | Top-1 | Top-5 | PSNR @ 75% | PSNR @ 90% | PSNR @ 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| G0 | 23.33% | 54.40% | 18.8093 | 16.6176 | 11.4930 |
| G3 | 25.22% | 55.92% | 18.8066 | 16.6236 | 11.6023 |

![两个被试的检索结果](assets/retrieval.svg)

G3 六组配对的 Top-1 均提高，平均增加 1.88 个百分点，按未舍入值计算。75% 遮挡下的 PSNR 平均变化为 −0.0027 dB，两名被试的变化方向相反。现有结果支持检索改善，尚不能说明补全细节稳定提高。测试划分在开发时已查看过。三个种子复用了相同刺激。

![六组配对差值](results/figures/paired.png)

### 对照报告

[报告原表](results/tables/report_tables.md)保留三份 Word 报告的 26 张编号表和实验二的版本对照表。下表链接到逐次实验数据和关键图。仓库只保留最终模型和 G0–G3 对照的运行代码。实验一、二及其余弃用方案可从存档重绘图表，未提供旧架构的重训入口。

| 报告及实验条件 | 数据 | 关键图 |
| --- | --- | --- |
| 一 · 单任务与联合训练，subj01，三个种子 | [九次测试](results/tables/baseline.csv) | [分种子比较](results/figures/baseline.png) |
| 二 · 两阶段整图重建，V2 为主，已弃用 | [三版结果](results/tables/two_stage.csv) · [V2 全部轮次](results/tables/v2_loss.csv) | [选模曲线](results/figures/v2_loss.png) · [粗图与精修](results/figures/two_stage.png) |
| 三 · 95% 训练、种子 42，G0–G3 对照 | [验证结果](results/tables/ablation.csv) · [逐轮损失](results/tables/training_loss.csv) | [分支损失](results/figures/training_loss.png) |
| 三 · 50%–95% 训练遮挡率，每档相差 5 个百分点 | [单种子扫描](results/tables/mask_sweep.csv) · [75% 三种子验证](results/tables/validation75.csv) | [固定评价难度的比较](results/figures/mask_sweep.png) |
| 三 · 75% 正式训练，两名被试、三个种子、两组模型 | [12 次测试](results/tables/final_test.csv) · [54 项配对统计](results/tables/paired.csv) | [检索](assets/retrieval.svg) · [配对差值](results/figures/paired.png) · [失败样例](results/figures/failure_cases.png) |

CSV 中 Top-1 和 Top-5 以 0–1 的比例记录，PSNR 单位为 dB。实验二对整图评分，不能把它与有可见图块的补全分数直接相减。遮挡扫描与最终验证表每次训练各列出两种选模结果，`selection=top1` 对应正式规则，`psnr90` 用于分析。正式表中 `correct`、`off`、`shuffle` 分别指正确配对、关闭脑调制、打乱配对。`final_test.csv` 的 `*_delta` 为正确减打乱，`paired.csv` 的 `delta` 为 G3 减 G0。任务不涉及分割，未计算 AP、Dice 或 clDice。

### 为什么保留 75%

种子 42 的两被试验证均值显示，G3 采用 70%、75%、80% 训练时，Top-1 分别为 46.17%、46.17%、46.50%，固定在 75% 评价时的 PSNR 分别为 18.6167、18.6127、18.6016 dB。70% 的补全略高，80% 的检索略高。选择 75% 是为了与原始实验保持相同的可见信息量，统一训练和主评价条件。这次扫描无法证明 75% 最优。

![高遮挡时帆船和冲浪者的细节丢失](results/figures/failure_cases.png)

每行从左至右依次为 75% 遮挡输入与 G3 输出、90% 遮挡输入与 G0、G3 输出、100% 遮挡下的 G3 输出。种子均为 42。帆船（subj01，3077）和冲浪者（subj02，3049）在高遮挡下难以辨认。75% 和 90% 的补全使用了真实可见图块，不能视为仅凭 fMRI 恢复原图。样例图只能说明这些个例。

## 仅复现图表

从仓库根目录执行以下命令即可重绘八张图，输出到 `reproduced/`。只需 Python 和 Pillow，无需 GPU、权重或 NSD 数据。数值图读取 `results/tables/`，样例图拼接 `results/samples/` 中的存档局部可见图和模型输出。复现样例排版不会重新运行模型。

```powershell
python -m pip install Pillow==11.1.0
python reproduce_figures.py --out ./reproduced
```

## 环境

原实验在 Windows、Python 3.13、PyTorch 2.10.0、Transformers 5.22.1 和支持 BF16 的 NVIDIA GPU 上完成。依赖版本记录在 [requirements.txt](requirements.txt)。以下命令在仓库根目录运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

若环境已有匹配版本的 CUDA 版 PyTorch 和 torchvision，可直接在该环境安装其余依赖。正式训练需要最后两项都为 True。使用 `--device cpu` 可在 CPU 上调试，计算精度和速度与正式实验有差别。

默认仅读取本地 Hugging Face 缓存。首次使用且缓存缺失时，为训练或评价命令添加 `--download`，获取 [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) 和 [ViT-MAE Base](https://huggingface.co/facebook/vit-mae-base)。视觉骨干冻结，训练参数包括脑编码器、检索头、温度参数和 MAE 解码器内的 AdaLN。首次下载需要联网，数据集需另行准备。

## 数据下载与预处理

使用 [Natural Scenes Dataset](https://naturalscenesdataset.org/) 的预处理版本 [webdataset_avg_new](https://huggingface.co/datasets/pscotti/naturalscenesdataset/tree/main/webdataset_avg_new)。请按数据提供方的要求获取和使用。仓库不含原始脑信号、完整刺激图像、数据分片或训练权重。以下命令通过 Hugging Face CLI 下载本实验使用的分片。若页面要求授权，先完成访问申请并运行 `hf auth login`。只使用一名被试时可去掉另一被试的匹配项。

```powershell
hf download pscotti/naturalscenesdataset --repo-type dataset --include "webdataset_avg_new/*/*_subj01_*.tar" --include "webdataset_avg_new/*/*_subj02_*.tar" --local-dir ./data
python preprocess.py --subjects subj01 subj02 --full
```

也可在下载页面手动保存分片。每名被试应有 18 份训练、1 份验证、2 份测试分片。保留文件名，不要解包或重新打包。已有数据放在其他位置时，在预处理、训练、推理和评价命令中指定 `--data "分片根目录"`，或修改 [configs/defaults.yaml](configs/defaults.yaml) 中的 `data`。根目录直接包含以下三个文件夹。

```text
data/webdataset_avg_new/
├── train/train_subj01_*.tar
├── val/val_subj01_*.tar
└── test/test_subj01_*.tar
```

subj02 的文件放入相同目录，将文件名中的被试编号换为 subj02。可以只准备一名被试。每个刺激包含同名前缀的三项内容。

| 后缀 | 用途 |
| --- | --- |
| `.nsdgeneral.npy` | 形状为 3 × D，逐列取平均。subj01 的 D 为 15,724，subj02 为 14,278 |
| `.coco73k.npy` | 刺激编号，用于检查集合重叠并生成固定掩码 |
| `.jpg` | 224 × 224 RGB 刺激图像 |

沿用分片的原始划分，每名被试训练、验证、测试条目依次为 8,700、300、1,000。按文件名和样本键排序，核验刺激编号在集合内唯一、集合间无交集。训练阶段读取测试索引仅用于划分检查，模型选择只使用验证集。

`preprocess.py` 在 `runs/manifests/<subject>.json` 记录样本数、有序编号和划分指纹。默认解码各集合第一条，`--full` 逐条检查体素形状、有限值及图像尺寸。预处理基于已有 WebDataset，不处理扫描仪原始 NIfTI。训练时复用 [fmri/data.py](fmri/data.py) 按需转换为 float32、对三行取均值，进入网络后逐样本做 LayerNorm。MAE 输入先除以 255，再按通道归一化，CLIP 使用其配套处理器。无需再保存一份大数据。

## 权重获取

预训练视觉模型从上方两个 Hugging Face 链接获取。任务权重有两种获取方式。

1. 从 [GitHub Releases 下载 NSD-mask75-checkpoints.zip](https://github.com/RayChen2378/fMRI-CLIP-MAE/releases/download/v1.0.0/NSD-mask75-checkpoints.zip)（799 MB）。包内是两名被试、种子 42/43/44、G0/G3 各自的 `best_top1.pt`，仅含可训练参数与配置。[逐文件 SHA-256 清单](results/tables/checkpoints.csv)同时记录所选轮次。解压到独立目录，避免覆盖自行训练的权重。
2. 没有权重包时，按下文训练生成对应的 `best_top1.pt`。独立压缩包不含优化器或 `last.pt`，仅供推理和评价。

假设权重包放在仓库的上一级目录，以下 PowerShell 命令会校验并解压权重，再使用一个验证样本推理。

```powershell
$zip = "../NSD-mask75-checkpoints.zip"
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne "f379241bde31fbca9ed4f2cf12e2210e0a34b88d86d13b6bacaa9cc1cd19c708") { throw "权重包校验失败" }
Expand-Archive -LiteralPath $zip -DestinationPath ./weights
python inference.py --out ./weights --subjects subj01 --seeds 42 --groups G3 --split val --image-id 13 --download
```

完整权重路径应为 `weights/mask75/subj01/42/G3/best_top1.pt`。使用该包时，将评价命令中的 `--out` 设为 `./weights`。运行自己的训练时，使用默认 `runs/` 或新目录。

## 训练与评价

### 单被试、单种子

```powershell
python train.py --subjects subj01 --seeds 42 --groups G3 --download
python inference.py --subjects subj01 --seeds 42 --groups G3 --image-id 3077 --rate 0.75
python evaluate.py --subjects subj01 --seeds 42 --groups G3
python visualize.py ./runs/mask75/test
```

G3 会自动执行预热，不依赖之前运行过 G0 或任何历史实验。缓存已经齐全时可省略 `--download`。中断后在原训练命令末尾加 `--resume`，从上个完整轮次恢复，已完成的训练会跳过。重新独立训练请指定新的 `--out` 目录，并在评价、绘图时使用相应路径。

推理默认同时执行检索和补全。`--image-id` 使用清单里的刺激编号，默认从测试集选择。`--task completion` 只做补全，`--task retrieval` 只检索。单独指定 `--rate 0.90` 或 `--rate 1.0` 切换推理难度，`--mask-ratio` 仍须与训练时一致。输出位于 `runs/mask75/inference/<subject>/<seed>/<group>/<split>/<image-id>/` 下。结果包含 `prediction.json`、检索前五名与余弦相似度，补全时另存原图、可见输入和补全图。检索需要对相应集合的全部候选图片提取特征。

### 完整复验

```powershell
python train.py --subjects subj01 subj02 --seeds 42 43 44 --groups G0 G3 --out ./study --download
python evaluate.py --subjects subj01 subj02 --seeds 42 43 44 --groups G0 G3 --out ./study
python visualize.py ./study/mask75/test
```

若已解压配套权重，可跳过训练，直接执行以下两条命令。评价会对每张图片分别运行三种遮挡率及脑条件对照，耗时比单样本推理长。

```powershell
python evaluate.py --subjects subj01 subj02 --seeds 42 43 44 --groups G0 G3 --out ./weights --download
python visualize.py ./weights/mask75/test
```

### 训练策略消融

| 组别 | CLIP 预热 | 联合阶段 MAE 权重 | 共享 MLP 学习率 |
| --- | --- | --- | --- |
| G0 | 无 | 固定 1 | 0.0001 |
| G1 | 10 轮 | 固定 1 | 0.0001 |
| G2 | 10 轮 | 逐渐增加 | 0.0001 |
| G3 | 10 轮 | 逐渐增加 | 0.00001 |

配置见 [configs/experiments.yaml](configs/experiments.yaml)。G2、G3 联合训练前五轮的 MAE 权重为 0.1、0.325、0.55、0.775、1，此后保持 1。CLIP 损失系数始终为 1。其余可训练层学习率为 0.0001。使用 AdamW，批大小 32，权重衰减 0.001，梯度范数上限 1。

早期四组消融使用 95% 训练遮挡率和种子 42。只需比较验证集时，运行下面的训练命令并检查各组 `result.json`。该组数据与上方正式结果分开保存。

```powershell
python train.py --subjects subj01 subj02 --seeds 42 --groups G0 G1 G2 G3 --mask-ratio 0.95 --download
```

单种子遮挡率扫描支持 `--mask-ratio` 从 0.50 到 0.95，每次增加 0.05。例如 `python train.py --subjects subj01 subj02 --groups G0 G3 --seeds 42 --mask-ratio 0.70 --out ./study --download`。历史扫描的多档验证分数已收录在表中，当前训练入口仅计算训练遮挡率和 90% 两档验证 PSNR。正式评价固定为 75%、90%、100%。

### 选模与结果文件

- 总预算最多 50 轮。预热阶段按验证 Top-1 选权重，同分看 Top-5，仍相同则保留较早的轮次。进入联合训练时重建优化器。
- 联合阶段至少训练 10 轮。检索排名和 90% 遮挡验证 PSNR 均连续 7 轮未改善时早停。两种权重分别保存，正式评价只用 `best_top1.pt` 完成两项任务。
- 训练输出位于 `runs/mask75/<subject>/<seed>/<group>/`，包含配置、训练历史、选模结果、最佳权重及用于续训的 `last.pt`。有预热的方案共用同一被试、同一种子下的 `warm/`。
- 评价时固定掩码种子 30042、打乱种子 10042。每张图在 75%、90%、100% 遮挡下分别保留 49、19、0 个图块。每档比较正确配对、关闭脑调制、十次无固定点打乱。SSIM 在隐藏图块内以 7 × 7 窗口计算。展示时才将真实可见像素放回。
- `test/summary.json` 汇总本次评价命令选择的所有模型。要生成完整的 `test/paired.csv`，请在同一次评价中包含 G0 与 G3。每名被试恰有三个配对种子时计算双侧 95% 配对 t 区间。单组评价时配对表只有表头。
- `visualize.py` 读取该次汇总，在测试目录生成 `retrieval.svg`、`final_test.csv`，在各被试与种子目录生成三档 `grid_*.png`。这些文件仅留在本地。

需要评价已有的单份权重时，可在单组评价命令后加 `--checkpoint /path/to/best_top1.pt`，同时指定对应被试、种子、组别和训练遮挡率。旧版检查点还校验原数据分片的绝对路径、大小和修改时间。新版通过分片名、大小与有序刺激编号核对划分。只加载来源可信的权重。

## 代码索引

| 文件 | 内容 |
| --- | --- |
| [configs/defaults.yaml](configs/defaults.yaml) · [configs/experiments.yaml](configs/experiments.yaml) | 数据和输出路径、骨干模型、训练预算、学习率和组别调度 |
| [preprocess.py](preprocess.py) | 核验数据并导出划分清单 |
| [train.py](train.py) | 训练调度、预热迁移、断点续训及双指标早停 |
| [inference.py](inference.py) | 单样本检索与图像补全 |
| [evaluate.py](evaluate.py) | 检索与补全评价、脑信号对照及样例导出 |
| [visualize.py](visualize.py) | 按被试绘制检索图和补全样例 |
| [reproduce_figures.py](reproduce_figures.py) | 根据已发布的结果表和存档样例重绘关键图 |
| [fmri/data.py](fmri/data.py) | 读取分片、检查配对、生成掩码 |
| [fmri/model.py](fmri/model.py) | BrainMLP、检索头、AdaLN 与视觉模型 |
| [fmri/engine.py](fmri/engine.py) | 优化器、单轮训练和验证 |
| [fmri/metrics.py](fmri/metrics.py) | 损失函数、检索、PSNR 和局部 SSIM |
| [fmri/checkpoint.py](fmri/checkpoint.py) | 权重保存、校验与加载 |
| [fmri/config.py](fmri/config.py) | 运行参数、预算与配置解析 |
| [fmri/results.py](fmri/results.py) | 同被试、同种子配对统计 |
