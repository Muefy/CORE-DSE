# CORE-DSE

用于多通道语音增强、目标语音提取和语音分离的 PyTorch 项目，包含离线数据合成、训练、全长推理与评估。

## 项目结构

```text
CORE-DSE/
├── configs/                # 数据合成、训练、推理和可视化配置
├── data/                   # 词级时间戳与多通道数据合成
├── models/                 # PyTorch 模型
│   ├── dse/                # 独立定向语音提取模型与特征 Probe
│   └── bss/                # 独立盲分离模型
├── scripts/
│   ├── training/           # 训练与任务队列入口
│   ├── inference/          # 推理与评估入口
│   └── visualization/      # Probe 可视化入口
├── utils/                  # 数据读取、损失和公共运行组件
├── archive/legacy_datasets/ # dev-local 上的历史数据读取器源码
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

准备 LibriSpeech、噪声库和各划分的语音索引 CSV。语音索引包含 `speaker_ID`、`subset` 和 `origin_path`。通过 [prepare_word_timestamps.py](data/audio/prepare_word_timestamps.py) 调用 Montreal Forced Aligner（MFA）或导入 TextGrid，将各划分的词级时间戳写入 `/data/ssd1/yifei.yang/Datasets/SimMC/word_timestamps/`，供两个场景通过 `paths.word_timestamps` 读取。

| 合成配置 | 默认输出目录 | 摆位与房间 |
|---|---|---|
| [Easy](configs/data/cfg_synthesis_easy.yaml) | `Easy_2D_ArrayA` | 二维同高，固定 2 人，矩形房间 |
| [Hard](configs/data/cfg_synthesis_hard.yaml) | `Hard_3D_ArrayA` | 三维摆位，1～5 人，小、中、大房型等概率 |

核对 YAML 中的素材路径，在 [generate.py](data/generate.py) 顶部用 `config_path` 选择场景后运行。合成结果保存到 `/data/ssd1/yifei.yang/Datasets/SimMC/` 下对应的输出目录。各划分的 CSV 通过相对路径指向混合和目标音频，注册语音与词级标注另有索引。

素材选择会检查实际读取窗口。噪声窗口静音时由 `annotation.noise_max_retries` 限制重选次数；混合语音在同一说话人内用 `speech_max_retries` 重选完整词窗口；注册窗口用 `enrollment_max_retries` 检查真实内容及所选 WAV 编码后的能量，仍保持注册录音与混合录音互斥。`runtime.sample_max_retries` 只处理既定场景的 RIR 渲染，`diffuse_max_retries` 独立处理扩散噪声渲染；`output_max_retries` 处理目标量化静音或末词到达越界，只重选对应说话人的片段。重试耗尽会明确失败，文件身份变化、解码错误、配置错误及写盘错误不会作为静音候选跳过。

卷积前还会检查源在当前响应及输出截窗下的实际可达区间，防止仅位于被截掉尾部的声音通过 FFT 舍入残差伪装成有效能量；此类问题在输出重试上限内只重选对应语音或点噪声素材。

每次合成使用配置指定的全局 `seed`，各阶段由划分、样本编号及重试编号派生独立子种子，失败重试不会推进后续样本或其他阶段的随机流。正常候选仍使用 `retry=0`；最终来源计划及注册清单记录成功种子、拒绝候选、重试次数和波形哈希。在相同代码、配置、外部素材与运行依赖下，可复现同样的选择及重试过程。

每条样本的混合及全部目标先暂存、回读验证，再发布；可捕获的发布异常会撤销本次文件，不覆盖已有音频。`generation_info.json` 在主进程推进或等待 worker 时约每两秒更新心跳及 `progress`，区分 worker 完成数 `completed` 和清单登记数 `written`。只有完整划分成功后才发布最终 CSV；输出目录仍要求新建，不支持旧任务续跑。

### 训练

在 [训练入口](scripts/training/) 选择脚本，例如 `train_2D.py`、`train_3D.py` 或 `train_doa_separation.py`。修改 [对应的 YAML](configs/training/) 中的 `data_root`、`exp_root` 和通道数，再运行脚本。`exp_root` 使用项目目录之外的绝对路径，服务器默认值为 `/data/ssd1/yifei.yang/EXP_Results/SimMC`；`trainer.exp_path` 通过 `${exp_root}/${network}` 生成实验目录前缀，启动时自动追加时间戳。训练队列的独立状态与日志默认保存到 `/data/ssd1/yifei.yang/EXP_Results/schedules/queue_training`。盲分离入口 `train_separation.py` 默认使用 FT-JNF 和 HybridLoss，增强训练入口仍需绑定模型。

串行训练可直接配置 [schedule_training_queue.py](scripts/training/schedule_training_queue.py) 的 `args`，然后运行该脚本。每项任务通过 `entry` 和 `config_path` 复用普通训练或 Probe 的完整 YAML，仅在 `overrides` 中填写参数差异。默认 `dry_run: True` 只预览和校验，改为 `False` 才会启动任务。

队列终端按“任务 i/n”显示任务名、模型标签和监督目标，并显示 GPU 组、日志及实验目录，报告完成、失败或取消状态。在 POSIX 系统的交互终端（例如 tmux）中直接运行队列时，调度器通过伪终端（pseudo-terminal，PTY）转发基础训练和 Probe 原有的 Rich 实时表格，按原逻辑原地刷新；重定向或管道输出则自动降级为周期文本，保留原有的 5 秒节流及阶段边界提示。初始化仍仅显示关键就绪提示，退出或取消时恢复终端光标。

需要实时表格时，应在 tmux 中直接运行队列命令，不在外层套 `tee`；`tee` 会使输出成为管道，从而采用周期文本。每次尝试仍独立保存调度目录下的 `attempts/<任务标识>/<尝试编号>/worker.log`，日志去除终端控制序列，便于直接阅读。训练结束后的自动推理评估沿用原流程，评估结束后执行下一项；评估失败会记录原因，训练失败会停止队列。

训练 YAML 的 `target_type` 同时控制训练、验证和 Probe 两阶段的监督目标。`dry` 读取对齐干声，`early_reb` 读取早期混响，两者都通过原 CSV 所在目录的 `annotations.jsonl` 定位 WAV。`null` 或省略时按主 CSV 的 `target_paths` 读取，适用于只有主索引的数据。更换监督类型时启动新实验。训练结束后的自动测试使用实验记录的同一目标类型。

训练 YAML 的 `trainer.checkpoint_interval_ratio` 控制周期权重的保留比例，范围为 `(0,1]`，默认或省略时为 `0.1`（每 10%）；`0.05` 表示每 5%，`0.2` 表示每 20%。各比例位置对应的 epoch 向上取整，并始终保留最后一轮。完整续训断点 `progress.tar` 仍每轮更新，验证榜单的 `keep_top_k` 独立生效。Probe 配置中的该参数仅控制底座阶段 stage1；阶段二仍为每个 head 保留唯一 MSE-best。旧冻结实验续训仍使用原有的 10% 策略，调整比例需新建实验。

在 [models/bss/](models/bss/) 可直接运行 FT-JNF、EaBNet、SpatialNet 和 TF-GridNet V2 自检。四个模型接收多麦混合波形和已知人数 `target_count`，返回对应的 1～5 路波形。

四个脚本在 CPU 自检后打印整体乘加运算量（MACs，单位 G，即十亿次）和模型总参数量（Params，单位 M，即百万个）。默认统计 16 kHz 的 1 秒波形、批量大小 1、`target_count=2`，统计参数在各脚本的 `args` 中调整；复杂度统计使用 `ptflops`，已验证版本为 `0.7.5`。`max_sources` 决定固定输出头容量，网络仍计算全部槽位，`target_count` 仅裁剪并恢复所需路数，不会减小参数量。

MACs 统计网络本体，包括卷积、全连接、循环层、支持的模块激活与归一化，以及补计的注意力矩阵乘法和分组全频线性映射；不计 STFT/iSTFT、复数掩码反解、逐点复乘与缩放，以及 EaBNet 末端复数波束形成的信号恢复运算。四个模型仅打印整体统计，不拆分模块。

训练会在启动 GPU worker 前统一校验训练、验证 CSV 及全部候选音频路径，并在本机临时目录准备索引。各 GPU 进程和 Probe 两阶段复用本次结果，无须新增配置；每次重新启动任务都会重新校验。启动终端仅提示数据准备完成、模型与并行设置就绪及首批训练数据就绪，Probe 按底座和探针阶段分别提示，不显示索引实时进度。任务执行期间应保持 CSV、WAV 和符号链接不变。完整协调进度与耗时见实验的 `logs/startup.log`，各进程初始化及首批等待见 `logs/startup/rank_<rank>.log`。这些临时索引不进入检查点身份，也不会用于后续自动推理。

新建实验的 TensorBoard 按 `01_Loss` 总损失、`02_Quality` 总体效果、`03_Probe` 各头误差、`04_Optimization` 优化状态、`05_Breakdown` 细分效果、`06_Timing` 耗时排序。分类内依次显示验证与训练损失、SI-SDR 与 PESQ、`ce` 与 `layer_1`～`layer_6` 的验证及训练 MSE、学习率与梯度范数、按说话人数和目标数量递增排列的细分 loss/SI-SDR/PESQ，以及整轮/训练/验证耗时；未知人数分组放最后。Probe 第二阶段的总损失标签使用 `valid_mse_total`、`train_mse_total`。只展示实际存在且有限的白名单指标，不绘制样本数、目标查询数、有效 PESQ 数、丢弃数、累计更新次数和其他未知字段；完整数据仍保留在 CSV 与检查点中。新分类沿用每轮一次的写入频率，不改变 run 或 epoch 横轴，不新增配置参数；布局版本随新实验快照保存，旧实验续训及完成态日志修复继续沿用原标签，不迁移历史 events。

### 推理与评估

在 [cfg_infer.yaml](configs/inference/cfg_infer.yaml) 填写训练实验目录，运行 [与训练任务对应的推理脚本](scripts/inference/)。默认 `csv_path: auto` 使用训练数据集的 `test/test.csv`。若使用其他测试集或训练索引不在标准的 `train/train.csv` 位置，请显式填写测试集 CSV。`mode: infer` 只生成预测，可使用无参考清单。DNSMOS 和 NISQA 权重随项目提供，来源和校验值见 [评估权重说明](utils/evaluation/pretrained/README.md)。手动评估通过顶层 `target_type` 选择 `dry`、`early_reb` 或 `null`。`dry` 和 `early_reb` 从测试 CSV 同目录的 `annotations.jsonl` 读取参考，`null` 使用 CSV 的目标路径。自动测试使用同一份推理配置确定测试集，并以训练实验记录的 `target_type` 为参考选择。显式选择参考类型需要支持该功能的冻结推理入口。

推理结果按 `<权重名>_outputs/<测试集名称>/<输出名>_output/` 保存，例如 `Easy_2D_ArrayA/model_output/` 和 `Easy_2D_ArrayA/probe_ce_output/`。`datasets[].name: auto` 从 CSV 所属数据集目录取名，跳过 `test` 等划分目录；也可显式指定唯一名称。配置中的 `output_names` 仍填写 `model`、`probe_ce` 等逻辑名称。

`audio/` 中的音频按完整测试 CSV 的样本顺序从 1 编号，位数由该测试集的样本总数决定：1000 条使用 `0001_enhanced.wav` 至 `1000_enhanced.wav`，多目标输出对应 `0001_target_01.wav` 等。多 GPU 和各输出分支共用相同的样本编号，清单中的原始 `sample_id` 保持不变。

测试集目录中的 `summary.csv` 和 `summary.txt` 按 PESQ、ESTOI、SDR 系列、SAR、SIR、DNSMOS 系列、NISQA 系列、SRMR 排列；文本指标保留四位小数。`overall.txt` 仅展示主模型的总体结果，ESTOI 转为百分数，带单位的信号指标标注 dB，数值保留两位小数。

### Probe 可视化

在 [cfg_visualize_probe.yaml](configs/visualization/cfg_visualize_probe.yaml) 填写 Probe 实验目录、带参考的测试集 CSV 和 `sample_ids`，再运行 [二维或三维可视化入口](scripts/visualization/)。
