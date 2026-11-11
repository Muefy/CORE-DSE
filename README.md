# CORE-DSE

用于多通道语音增强、目标语音提取和语音分离的 PyTorch 项目，包含离线数据合成、训练、全长推理与评估。

## 项目结构

```text
CORE-DSE/
├── configs/                # 数据合成、训练、推理和可视化配置
├── data/                   # 词级时间戳与多通道数据合成
├── models/                 # PyTorch 模型
├── scripts/
│   ├── training/           # 训练与任务队列入口
│   ├── inference/          # 推理与评估入口
│   └── visualization/      # Probe 可视化入口
├── utils/                  # 数据读取、损失和公共运行组件
├── archive/legacy_datasets/ # 历史数据读取器源码
└── requirements.txt
```

## 安装

使用 Python 3.10 或更高版本。先安装与设备匹配的 PyTorch 和 TorchAudio，再在仓库根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

SoundCompass-DSE 另需在匹配的 CUDA 环境中安装 [Mamba](https://github.com/state-spaces/mamba) 和 [FlashAttention](https://github.com/Dao-AILab/flash-attention)。

## 快速开始

### 数据合成

准备 LibriSpeech、噪声库和各划分的语音索引 CSV。语音索引包含 `speaker_ID`、`subset` 和 `origin_path`。通过 [prepare_word_timestamps.py](data/audio/prepare_word_timestamps.py) 调用 Montreal Forced Aligner（MFA）或导入 TextGrid，将各划分的词级时间戳写入 `/data/ssd1/yifei.yang/DataSets/SimMC/word_timestamps/`，供两个场景通过 `paths.word_timestamps` 读取。

| 合成配置 | 默认输出目录 | 摆位与房间 |
|---|---|---|
| [Easy](configs/data/cfg_synthesis_easy.yaml) | `Easy_2D_ArrayA` | 二维同高，2～5 人，矩形房间 |
| [Hard](configs/data/cfg_synthesis_hard.yaml) | `Hard_3D_ArrayA` | 三维摆位，1～5 人，小、中、大房型等概率 |

核对 YAML 中的素材路径，在 [generate.py](data/generate.py) 顶部用 `config_path` 选择场景后运行。合成结果保存到 `/data/ssd1/yifei.yang/DataSets/SimMC/` 下对应的输出目录。各划分的 CSV 通过相对路径指向混合和目标音频，注册语音与词级标注另有索引。

### 训练

在 [训练入口](scripts/training/) 选择脚本，例如 `train_2D.py`、`train_3D.py` 或 `train_doa_separation.py`。修改 [对应的 YAML](configs/training/) 中的 `data_root`、通道数和实验输出路径，再运行脚本。增强和盲分离入口需要接入模型。

### 推理与评估

在 [cfg_infer.yaml](configs/inference/cfg_infer.yaml) 填写训练实验目录，运行 [与训练任务对应的推理脚本](scripts/inference/)。默认 `csv_path: auto` 使用训练数据集的 `test/test.csv`。若使用其他测试集或训练索引不在标准的 `train/train.csv` 位置，请显式填写测试集 CSV。`mode: infer` 只生成预测，可使用无参考清单。启用 DNSMOS 或 NISQA 时，按 [评估权重说明](utils/evaluation/pretrained/README.md) 准备权重。训练后自动评估也使用这份配置。

### Probe 可视化

在 [cfg_visualize_probe.yaml](configs/visualization/cfg_visualize_probe.yaml) 填写 Probe 实验目录、带参考的测试集 CSV 和 `sample_ids`，再运行 [二维或三维可视化入口](scripts/visualization/)。
