# CORE-DSE

用于多通道语音增强、声源定位、目标语音提取和语音分离的 PyTorch 项目，包含离线数据合成、训练、全长推理与评估。

## 项目结构

```text
CORE-DSE/
├── configs/                # 数据合成、训练、推理和分析配置
├── data/                   # 词级时间戳与多通道数据合成
├── models/                 # PyTorch 模型
│   ├── dse/                # 独立定向语音提取模型与特征 Probe
│   ├── ssl/                # 多声源定位与空间表征
│   └── bss/                # 独立盲分离模型
├── scripts/
│   ├── training/           # 训练与任务队列入口
│   ├── inference/          # 推理与评估入口
│   └── analysis/           # 空间响应分析和 Probe 可视化入口
├── utils/                  # 数据读取、损失和公共运行组件
├── archive/legacy_datasets/ # dev-local 上的历史数据读取器源码
└── requirements.txt
```

## 安装

使用 Python 3.10 或更高版本。先安装与设备匹配的 PyTorch 和 TorchAudio，再在仓库根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

SoundCompass 另需在匹配的 CUDA 环境中安装 [Mamba](https://github.com/state-spaces/mamba) 和 [FlashAttention](https://github.com/Dao-AILab/flash-attention)。

IPDNet2 需要与 PyTorch 匹配的 Mamba CUDA 扩展。模型实现见 [IPDNet2.py](models/ssl/IPDNet2.py)。

## 快速开始

### 数据合成

准备 LibriSpeech、噪声库和各划分的语音索引 CSV。语音索引包含 `speaker_ID`、`subset` 和 `origin_path`。通过 [prepare_word_timestamps.py](data/audio/prepare_word_timestamps.py) 调用 Montreal Forced Aligner（MFA）或导入 TextGrid，将各划分的词级时间戳写入 `/data/ssd1/yifei.yang/Datasets/SimMC/word_timestamps/`，供两个场景通过 `paths.word_timestamps` 读取。

| 合成配置 | 默认输出目录 | 摆位与房间 |
|---|---|---|
| [Easy](configs/data/cfg_synthesis_easy.yaml) | `Easy_2D_ArrayA` | 二维同高，固定 2 人，矩形房间 |
| [Hard](configs/data/cfg_synthesis_hard.yaml) | `Hard_3D_ArrayA` | 三维摆位，1～5 人，小、中、大房型等概率 |

核对 YAML 中的素材路径，在 [generate_dataset.py](data/generate_dataset.py) 顶部用 `config_path` 选择场景后运行。合成结果保存到 `/data/ssd1/yifei.yang/Datasets/SimMC/` 下对应的输出目录。各划分的 CSV 通过相对路径指向混合和目标音频，注册语音与词级标注另有索引。

合成的 `acoustics.target_type` 是有序列表，默认 `[early_reb, direct]`，也可显式加入 `dry`。主 CSV 使用首种参考，`annotations.jsonl` 保存每种参考的路径。直达声和混合共享 Mic 0 的传播时基，保留距离衰减及所用声学后端的频率响应。干声将 Mic 0 的直达时延取为最近整数采样点，仅平移原始语音，随后沿用共同电平控制。

音频按划分总数补齐样本编号。例如 1,000 条测试样本使用 `0001` 至 `1000`。混合放在 `test/mixture/0001_mix.wav`，参考放在 `test/reference/direct/speaker_00/0001_ref_00.wav` 等位置。参考目录和文件名的说话人编号均从 `00` 开始。注册语音和对应清单位于同一划分，合成参数、场景明细和复现入口分别保存在根目录的 `generation_info.json`、`synthesis_metadata.jsonl` 和 `codes/`。

含 `test` 的合成完成后自动评估 Mic 0 混合。各参考的波形指标、共享指标和运行记录写入 `test/metrics/`，摘要写入 `test/summary.txt` 和 `test/overall.txt`。评估最多使用四张可见 GPU，以 `evaluation.min_free_vram_gib` 筛选剩余显存。缺少符合条件的设备时记录待运行状态，可用 [evaluate_test_mixture.py](scripts/inference/evaluate_test_mixture.py) 补跑。

独立控制变量测试使用 [cfg_synthesis_test.yaml](configs/data/cfg_synthesis_test.yaml) 和 [generate_test_datasets.py](data/generate_test_datasets.py)。YAML 的公共设置只作用于独立测试；`tests` 依次给出特点名称和分组参数覆盖，生成 `Test_3D_ArrayA_Spk1` 等目录，不启用 train、valid。默认六项人数为 1、2、3、4、5、7，SIR 为 0 dB、SNR 为 −5 dB、各房型 RT60 为 0.5 秒，仅生成 `early_reb`。原 Easy/Hard 配套规则保持各自配置。

[cfg_synthesis_test_snr.yaml](configs/data/cfg_synthesis_test_snr.yaml) 固定四人，依次生成 `SNR-10dB`、`SNR-5dB`、`SNR0dB`、`SNR10dB` 四个独立测试集；其他声学、素材和根种子设置沿用人数实验。该批仅使用 Whisper 计算 mixture WER；mixture 自动评估默认不计算 CER。

[cfg_synthesis_test_rt60.yaml](configs/data/cfg_synthesis_test_rt60.yaml) 固定四人、SNR −5 dB、逐干扰人 SIR 0 dB，依次生成 `RT0.3s`、`RT0.5s`、`RT0.8s`、`RT1.3s`；三类房间的 RT60 同步覆盖。[cfg_synthesis_test_sir.yaml](configs/data/cfg_synthesis_test_sir.yaml) 固定四人、SNR −5 dB、RT60 0.5 s，依次生成 `SIR-15dB`、`SIR-10dB`、`SIR-5dB`、`SIR0dB`。SIR 使用 Mic0 第一位说话人与每位其他说话人的完整混响能量比，因此 −15 dB 表示其他每位比第一位强 15 dB；两批均只生成 `early_reb`。

[cfg_synthesis_test_single_speaker.yaml](configs/data/cfg_synthesis_test_single_speaker.yaml) 固定单人，复用 `Test_3D_ArrayA_Spk1_SNR-5_RT0.5` 基准，新增 SNR −10/0/10 dB 和 RT60 0.3/0.8/1.3 s 六个条件。单人没有 SIR 缩放，目录名省略 SIR；独立入口也会去掉单人任务名称中的 SIR 字段，并在合成前拒绝重复输出目录。

合成配置中的 `cache.enabled/root/refresh` 控制跨任务素材索引，默认启用，服务器缓存位于 `/data/ssd1/yifei.yang/Datasets/SimMC/.cache/corpus_indexes`。基础音频头按文件大小和修改时间增量更新，噪声划分、注册池与混合候选按实际依赖分别复用；SNR、混响、人数和阵列变化不会重复打开整库音频头。改随机种子只更新相关派生池，实际读取仍校验音频身份。首次建立持久缓存仍需全量检查一次，缓存不进入冻结快照或输入身份。

mixture 报告保持现有目录及逐条评分文件，汇总内部按每种参考类型分别展示 `speaker_all` 和 `speaker_0`，后者固定原说话人索引 0；SpkSim、WER 按相同说话人范围汇总并跨参考类型复用。无参考指标只展示一次，分节为 `[non_intrusive]`，汇总 CSV 的 `speaker_scope` 用于区分两套统计。独立批次仍逐集合成、逐集评估。

新评估的 `asr.models` 可选择 `[whisper]`、`[qwen]` 或 `[whisper, qwen]`，分别对应固定版本的 Whisper large-v3-turbo 和 Qwen3-ASR-0.6B；合成配置位于 `evaluation.asr`。每个模型的 WER、CER 共用一次转录，输出名称为 `WER (%, Whisper)`、`WER (%, Qwen)` 等，逐条与汇总均为百分数。汇总按参考总词数、字符数加权，`transcripts.csv` 的 `asr_model` 区分转录来源。

ASR 在独立 `Conda_AALab_asr` 环境的持久子进程中批量运行，依赖见 [requirements-asr.txt](requirements-asr.txt)；主训练环境无需升级。`asr.python_executable` 可显式设置解释器，null 默认寻找同级环境，也可使用 `CORE_DSE_ASR_PYTHON`。在 [prepare_asr_resources.py](scripts/inference/prepare_asr_resources.py) 中准备本地权重后，评估仅离线读取并校验选中模型的资源。旧 `pretrained/wer/` 继续供历史冻结入口使用。新多 ASR 不会自动替换正在运行的冻结训练队列。

`runtime.metric_batch_size` 控制评估进程的样本预读块，`asr.batch_size` 和 `max_batch_seconds` 限制 ASR 的波形批量。SpkSim、UTMOS 仅对等长完整波形组批，NISQA 保留逐条特征并用真实窗口掩码组批；显存不足会缩小批次，计时与实际批量记录在评估运行信息中。

`runtime.metric_cpu_workers` 是整轮 CPU 指标预算，服务器默认 32，并受进程可用 CPU 和 cgroup 限制；不是每张 GPU 各 32。每卡保留一个神经指标进程，CPU 子进程以单线程计算 PESQ、ESTOI 和 CPU DNSMOS。`metric_prefetch_batches` 默认 2，使有界样本块的 CPU 与 GPU 计算重叠，ASR 默认仍使用 4 条／40 秒。PESQ 参考资格沿用参考自比较定义，按波形内容、采样率和实现版本缓存于 `.cache/pesq_reference`，不以跳过检查改变统计口径。

素材选择会检查实际读取窗口。噪声窗口静音时由 `annotation.noise_max_retries` 限制重选次数；混合语音在同一说话人内用 `speech_max_retries` 重选完整词窗口；注册窗口用 `enrollment_max_retries` 检查真实内容及所选 WAV 编码后的能量，仍保持注册录音与混合录音互斥。`runtime.sample_max_retries` 只处理既定场景的 RIR 渲染，`diffuse_max_retries` 独立处理扩散噪声渲染；`output_max_retries` 处理目标量化静音或末词到达越界，只重选对应说话人的片段。重试耗尽会明确失败，文件身份变化、解码错误、配置错误及写盘错误不会作为静音候选跳过。

卷积前还会检查源在当前响应及输出截窗下的实际可达区间，防止仅位于被截掉尾部的声音通过 FFT 舍入残差伪装成有效能量；此类问题在输出重试上限内只重选对应语音或点噪声素材。

每次合成使用配置指定的全局 `seed`，各阶段由划分、样本编号及重试编号派生独立子种子，失败重试不会推进后续样本或其他阶段的随机流。正常候选仍使用 `retry=0`；最终来源计划及注册清单记录成功种子、拒绝候选、重试次数和波形哈希。在相同代码、配置、外部素材与运行依赖下，可复现同样的选择及重试过程。

每条样本的混合及全部目标先暂存、回读验证，再发布；可捕获的发布异常会撤销本次文件，不覆盖已有音频。`generation_info.json` 在主进程推进或等待 worker 时约每两秒更新心跳及 `progress`，区分 worker 完成数 `completed` 和清单登记数 `written`。只有完整划分成功后才发布最终 CSV；输出目录仍要求新建，不支持旧任务续跑。

### 训练

`Hard_3D_ArrayB` 的两项任务分别训练，均使用 16 kHz、8 通道混合语音的前 4 秒。

| 任务 | 模型 | 训练入口 | 默认配置 |
| --- | --- | --- | --- |
| 三维声源定位 | IPDNet2 | [train_3D_ssl.py](scripts/training/train_3D_ssl.py) | [cfg_train_3D_ssl.yaml](configs/training/cfg_train_3D_ssl.yaml) |
| 三维定向语音提取 | SpatialNet_CORE_Lw | [train_3D.py](scripts/training/train_3D.py) | [cfg_train_3D.yaml](configs/training/cfg_train_3D.yaml) |

在 [训练入口](scripts/training/) 选择脚本，例如 `train_2D.py`、`train_3D.py` 或 `train_doa_separation.py`。修改 [对应的 YAML](configs/training/) 中的 `data_root`、`exp_root` 和通道数，再运行脚本。`exp_root` 使用项目目录之外的绝对路径，服务器默认值为 `/data/ssd1/yifei.yang/EXP_Results/SimMC`；`trainer.exp_path` 通过 `${exp_root}/${network}` 生成实验目录前缀，启动时自动追加时间戳。训练队列的独立状态与日志默认保存到 `/data/ssd1/yifei.yang/EXP_Results/schedules/queue_training`。盲分离入口 `train_separation.py` 默认使用 SpatialNet、Hard_3D_ArrayA 和 HybridLoss，增强训练入口仍需绑定模型。

串行训练可直接配置 [schedule_training_queue.py](scripts/training/schedule_training_queue.py) 的 `args`，然后运行该脚本。每项任务通过 `entry` 和 `config_path` 复用普通训练或 Probe 的完整 YAML，仅在 `overrides` 中填写参数差异。默认 `dry_run: True` 只预览和校验，改为 `False` 才会启动任务。

队列终端按“任务 i/n”显示任务名、模型标签和监督目标，并显示 GPU 组、日志及实验目录，报告完成、失败或取消状态。在 POSIX 系统的交互终端（例如 tmux）中直接运行队列时，调度器通过伪终端（pseudo-terminal，PTY）转发基础训练和 Probe 原有的 Rich 实时表格，按原逻辑原地刷新；重定向或管道输出则自动降级为周期文本，保留原有的 5 秒节流及阶段边界提示。初始化仍仅显示关键就绪提示，退出或取消时恢复终端光标。

需要实时表格时，应在 tmux 中直接运行队列命令，不在外层套 `tee`；`tee` 会使输出成为管道，从而采用周期文本。每次尝试仍独立保存调度目录下的 `attempts/<任务标识>/<尝试编号>/worker.log`，日志去除终端控制序列，便于直接阅读。训练结束后的自动推理评估沿用原流程，评估结束后执行下一项；评估失败会记录原因，训练失败会停止队列。

训练 YAML 的 `target_type` 同时控制训练、验证和 Probe 两阶段的监督目标。`early_reb` 为早期混响，`direct` 为参考麦处的直达声，`dry` 为对齐干声。三种类型都通过 CSV 所在目录的 `annotations.jsonl` 定位 WAV。`null` 或省略时按主 CSV 的 `target_paths` 读取，适用于只有主索引的数据。更换监督类型时启动新实验。训练结束后的自动测试使用实验记录的同一目标类型。

训练 YAML 的 `trainer.checkpoint_interval_ratio` 控制周期权重的保留比例，范围为 `(0,1]`，默认或省略时为 `0.1`（每 10%）；`0.05` 表示每 5%，`0.2` 表示每 20%。各比例位置对应的 epoch 向上取整，并始终保留最后一轮。完整续训断点 `progress.tar` 仍每轮更新，验证榜单的 `keep_top_k` 独立生效。Probe 配置中的该参数仅控制底座阶段 stage1；阶段二仍为每个 head 保留唯一 MSE-best。旧冻结实验续训仍使用原有的 10% 策略，调整比例需新建实验。

在 [models/bss/](models/bss/) 可直接运行 FT-JNF、EaBNet、SpatialNet 和 TF-GridNet V2 自检。四个模型接收多麦混合波形和已知人数 `target_count`，返回对应的 1～5 路波形。

四个脚本在 CPU 自检后打印整体乘加运算量（MACs，单位 G，即十亿次）和模型总参数量（Params，单位 M，即百万个）。默认统计 16 kHz 的 1 秒波形、批量大小 1、`target_count=2`，统计参数在各脚本的 `args` 中调整；复杂度统计使用 `ptflops`，已验证版本为 `0.7.5`。`max_sources` 决定固定输出头容量，网络仍计算全部槽位，`target_count` 仅裁剪并恢复所需路数，不会减小参数量。

MACs 统计网络本体，包括卷积、全连接、循环层、支持的模块激活与归一化，以及补计的注意力矩阵乘法和分组全频线性映射；不计 STFT/iSTFT、复数掩码反解、逐点复乘与缩放，以及 EaBNet 末端复数波束形成的信号恢复运算。四个模型仅打印整体统计，不拆分模块。

直接运行 [IPDNet2.py](models/ssl/IPDNet2.py) 可查看输入编码、跨频带建模、窄带时序建模和输出头的 MACs、参数量及占比。默认使用 Array B 的 large 五槽配置，输入为 16 kHz、1 秒、8 通道，批量为 1。安装匹配的 `mamba_ssm` 后可以在 CPU 上统计。普通层沿用 DSE 的 ptflops 口径，Mamba 按序列长度估算投影、因果卷积、状态扫描和门控开销。统计不含 STFT、输入幅度归一化和方向搜索。

独立定位通过 `network_config.head` 选择输出头，默认 `dpipd` 使用原始声源三维坐标构造相位差标签。large 模型还支持两种七阶球谐输出头，`sh_bottleneck` 先对各频带做 128 维投影和 SiLU 激活，`sh_direct` 直接拼接主干特征做线性预测。两者每个输出帧均为每个声源槽位生成 128 维特征。

三种输出头均使用 `train_3D_ssl.py`。训练和验证 CSV 按划分目录名、`sample_id` 与 `data_root/synthesis_metadata.jsonl` 对齐，仅读取混音和几何标签。Array B 默认使用 8 个通道、5 个槽位和 0°～90° 的俯仰搜索范围。训练时固定阵列坐标、通道顺序和声速，定位模板在各进程独立构造。

定位训练与三维提取共用采样轮次、学习率调度和实验管理。TensorBoard 的 `02_Localization` 记录定位指标。验证按损失和 F1@5° 分榜保留权重，自动评估使用最低损失权重。通过 `runtime.init_checkpoint` 指定结构匹配的旧权重可初始化新实验。完整续训设置 `runtime.resume_path`，旧版独立定位实验沿用原冻结入口和调度器。

[SoundCompass.py](models/dse/SoundCompass.py) 也可直接运行并打印整体 MACs 和参数量，默认统计 16 kHz、一秒、批量大小 1 的六麦输入。其 `args` 可设置 CUDA 设备、音频长度、批大小和网络参数，统计使用官方 Mamba/FlashAttention 后端及 BF16 自动混合精度，包含 Gabor 窗参数预测网络、子带条件、DeepASA 和两个解码头。FlashAttention 和 Mamba-2 的融合运算另行补计；SSD 按实际序列长度估算稠密分块 MACs，不代表含内核填充及因果剪枝的硬件指令数，不计 FFT/iSTFT、高斯窗逐点生成、SPIN、球谐编码和复频谱恢复。

DSE 主类可直接配置精细增强器（FE）主干：SpatialNet 使用 `spatialnet_*`，JNF 使用 `ftjnf_*`，EaBNet 使用 `eabnet_*`，TFGridNet 使用 `tfgridnet_*`。省略这些参数时保持原网络结构；JNF 的 `ftjnf_dropout` 独立于粗提取器的 `dropout`。SCFusion 和 DSENet 保持原有完整主干接口。

训练会在启动 GPU worker 前统一校验训练、验证 CSV 及全部候选音频路径，并在本机临时目录准备索引。各 GPU 进程和 Probe 两阶段复用本次结果，无须新增配置；每次重新启动任务都会重新校验。启动终端仅提示数据准备完成、模型与并行设置就绪及首批训练数据就绪，Probe 按底座和探针阶段分别提示，不显示索引实时进度。任务执行期间应保持 CSV、WAV 和符号链接不变。完整协调进度与耗时见实验的 `logs/startup.log`，各进程初始化及首批等待见 `logs/startup/rank_<rank>.log`。这些临时索引不进入检查点身份，也不会用于后续自动推理。

新建实验的 TensorBoard 按 `01_Loss` 总损失、`02_Quality` 总体效果、`03_Probe` 各头误差、`04_Optimization` 优化状态、`05_Breakdown` 细分效果、`06_Timing` 耗时排序。分类内依次显示验证与训练损失、SI-SDR 与 PESQ、`ce` 与 `layer_1`～`layer_6` 的验证及训练 MSE、学习率与梯度范数、按说话人数和目标数量递增排列的细分 loss/SI-SDR/PESQ，以及整轮/训练/验证耗时；未知人数分组放最后。Probe 第二阶段的总损失标签使用 `valid_mse_total`、`train_mse_total`。只展示实际存在且有限的白名单指标，不绘制样本数、目标查询数、有效 PESQ 数、丢弃数、累计更新次数和其他未知字段；完整数据仍保留在 CSV 与检查点中。新分类沿用每轮一次的写入频率，不改变 run 或 epoch 横轴，不新增配置参数；布局版本随新实验快照保存，旧实验续训及完成态日志修复继续沿用原标签，不迁移历史 events。

### 推理与评估

#### 三维声源定位

项目入口 [infer_3D_ssl.py](scripts/inference/infer_3D_ssl.py) 读取 [cfg_infer_ssl.yaml](configs/inference/cfg_infer_ssl.yaml)。设置 `experiment_dir` 为训练实验目录，或从该实验的 `codes` 目录启动冻结入口。可按 `loss` 或 `f1_5deg` 榜单、名次或显式文件选择权重。

| 模式 | 输入与行为 |
|---|---|
| `infer` | CSV 只需 `sample_id` 和相对 CSV 目录的 `mixture_path`。实录音频须匹配训练阵列、通道顺序和采样率。每条混音按原长定位，末尾不足一组的帧丢弃。 |
| `evaluate` | `prediction_run` 指向已有的 `<权重名>_outputs` 目录。CSV 补充 `speaker_doas_deg`，可另提供 `num_speakers`、`target_index`。复用同一批预测重新评分。 |
| `infer_evaluate` | 直接执行推理和评分。`csv_path: auto` 从训练索引定位同一数据集的 `test/test.csv`。可通过 `scene_metadata` 提供额外场景条件用于分组。 |

预测保存在 `<权重名>_outputs/<数据集>/model_output/` 下，`outputs.csv` 索引逐条 `predictions/*.npz`。文件记录各帧的中心时刻、槽位、角度、存在判决和模板匹配残差。方位从 +Y 朝 +X 增大，取值为 [0°, 360°)，俯仰折叠至上半球。槽位顺序不代表说话人身份。更改容差和存在阈值可以直接复评。重新搜索网格需预先开启 `output.save_raw_predictions`，如需分析主干特征可开启 `output.save_spatial_features`。

`overall.txt` 依次展示声源检测与计数、定位精度、检测与定位联合指标、按人数分组的结果和基础统计。完整的总体与各场景分组指标保存在 `summary.csv` 和 `model_output/summary.json`，逐样本指标见 `model_output/metrics.csv`。文本报告以百分比显示各项比率，CSV 和 JSON 保留原始比值。无可配对声源时角误差显示为 `N/A`。

- 计数按有效定位帧统计，以场景登记人数为真值，不使用逐帧 VAD。`count_accuracy`、`count_underestimation_rate`、`count_overestimation_rate` 分别统计数量正确、低估和高估的帧占比。按 `num_speakers` 分组读取 `predicted_count_<k>_frames` 可还原真实人数与预测人数的混淆矩阵。
- 定位误差先最大化配对数，再最小化球面角误差总和。`mae_unthresholded_deg`、`azimuth_mae_unthresholded_deg` 和 `elevation_mae_unthresholded_deg` 共用同一组不限角度的一对一配对，方位角取最短环绕差，俯仰角折叠至上半球。分位数和大误差比例按这些配对的球面角误差统计。
- 联合指标在每个容差下独立匹配。文本显示 5° 和已配置的 10°，其他容差仍完整导出。`mae_matched_5deg` 及其两轴分量只统计 5° 内的命中对。MDR 和 FAR 均采用 5° 容差，分母均为真实声源帧数。

#### RealMC 实录测试集

在 [cfg_evaluate_realmc.yaml](configs/inference/cfg_evaluate_realmc.yaml) 中填写每套实录的 `datasets[].csv_path` 和通道数，运行 [evaluate_realmc.py](scripts/inference/evaluate_realmc.py)。测试集的 CSV、标注和注册清单都在同一目录。A、B 分别使用 6 和 8 通道，模型评估时分开配置对应的训练实验。

`mode: mixture` 直接评测 Mic 0。对每个有早期声参考的目标计算 WB-PESQ、ESTOI、SI-SDR，并评估声纹和中文 CER。DNSMOS、UTMOS、NISQA 和 SRMR 每段混音计算一次。全部目标缺早期声参考的混音会跳过，样本编号写入 `metrics/run.json`。早期声报告位于 `metrics/early_reb/`，共享指标位于 `metrics/shared/`，目录根处有 `overall.txt` 和 `summary.txt`。

将 `mode` 改为 `infer`、`evaluate` 或 `infer_evaluate` 可使用现有逐方向评测流程。`target_count: null` 按每行登记的方向评测。`datasets[].language: zh` 选用中文识别和规范化，默认配置下 Whisper Turbo 与 Qwen3-ASR-0.6B 各给一份 CER，以近讲机器转写为参考。中文 CER 使用 OpenCC 统一简繁体，在评估主环境按 `requirements.txt` 安装对应依赖。

实录评测入口生成的提取音频沿用清单中的 `sample_id`。例如 `01_0000_est_00.flac` 对应混音 `01_0000_mix.wav` 和同一槽位的参考 `01_0000_ref_00.wav`。槽位从 `00` 开始，实际说话人 ID 由 `annotations.jsonl` 给出。补评通过 `outputs.csv` 读取已有音频。

在 [cfg_infer.yaml](configs/inference/cfg_infer.yaml) 填写训练实验目录，运行 [与训练任务对应的推理脚本](scripts/inference/)。默认 `csv_path: auto` 使用训练数据集的 `test/test.csv`。若使用其他测试集或训练索引不在标准的 `train/train.csv` 位置，请显式填写测试集 CSV。`mode: infer` 只生成预测，可使用无参考清单。DNSMOS 和 NISQA 权重随项目提供，来源和校验值见 [评估权重说明](utils/evaluation/pretrained/README.md)。手动评估通过顶层 `target_type` 选择 `early_reb`、`direct`、`dry` 或 `null`。指定参考类型时从测试 CSV 同目录的 `annotations.jsonl` 读取参考，`null` 使用 CSV 的目标路径。自动测试使用同一份推理配置确定测试集，并以训练实验记录的 `target_type` 为参考选择。显式选择参考类型需要支持该功能的冻结推理入口。

推理结果按 `<权重名>_outputs/<测试集名称>/<输出名>_output/` 保存，例如 `Easy_2D_ArrayA/model_output/` 和 `Easy_2D_ArrayA/probe_ce_output/`。`datasets[].name: auto` 从 CSV 所属数据集目录取名，跳过 `test` 等划分目录；也可显式指定唯一名称。配置中的 `output_names` 仍填写 `model`、`probe_ce` 等逻辑名称。

当前 DSE 入口可复用历史实验的冻结模型并使用新版评估。单目标提取沿用 CSV 的 `target_index`，逐 DOA 分离才遍历全部方向。每个评估进程逐块更新 `performance.json`：`ASR_whisper`、`ASR_qwen` 的 `seconds` 为累计解码耗时，`load_seconds` 单独记录模型初始化耗时；多卡汇总为各卡时间之和，与整个任务的实际经过时间不同。

通用推理入口的 `audio/` 音频按完整测试 CSV 的样本顺序从 1 编号，位数由该测试集的样本总数决定。说话人编号从 `00` 开始。1,000 条仅提取索引为 0 的说话人的输出使用 `0001_est_00.flac` 至 `1000_est_00.flac`，提取索引为 2 的说话人时使用 `0001_est_02.flac`。多 GPU 和各输出分支共用相同的样本编号，清单中的原始 `sample_id` 保持不变。

推理输出使用单通道 PCM16 FLAC，评估兼容 FLAC 与既有 PCM16 WAV，统一核对解码后的波形校验值。顶层 `save_audio_count` 默认 `null`，保留每个测试集及输出分支的全部音频，便于后续补评。填入正整数时，整个测试集仍参与推理和评分，成功后只保留测试 CSV 前若干条样本的全部输出路。`outputs.csv` 列出实际保存的音频，`run.json` 的 `audio_retention` 记录完整样本数及保留数。对已裁剪的测试集进行全量补评或后处理，需要先恢复完整预测音频。

盲分离有参考时，按整段 SI-SDR 最优配对保存音频，`est_00`、`est_01` 等对应 CSV 中的参考说话人顺序，与逐 DOA 分离一致。无参考时按模型输出槽位保存。`outputs.csv` 保留模型的原始 `prediction_index`，文件路径指向实际保存的编号。单独评估可按当前参考重新计算配对，已有文件的编号由保存时的参考顺序决定。

默认评估包括 SpkSim、WER 和 UTMOS。SpkSim 对比每路输出与标注指定的独立注册语音，WER 将 Whisper Large-v3 的英文转写与片段标注比较，UTMOS22 Strong 预测输出语音自然度。运行前按 [评估权重说明](utils/evaluation/pretrained/README.md) 准备权重。已完成的盲分离和逐 DOA 分离实验可用 [补评入口](scripts/inference/supplement_evaluation.py) 的 `args` 指定测试结果目录，复用保存的音频和配对，补算这三项及 SAR、SIR。

已保存 `model_output/audio` 和 `outputs.csv` 的 DSE 测试结果可用 [PASE 后处理入口](scripts/inference/infer_postfilter.py) 增强。通过 `args["audio_dirs"]` 指定一个或多个源音频目录，`models` 默认为 `unipase_ft`，还可选 `unipase_official`、`stupase_ft`、`stupase_official`。在 g12 上默认从 `/data/ssd1/yifei.yang/EXP_Results/SimMC/DSE_Postfilters` 加载推理包。使用 StuPASE 时，按包内说明补装 `torchdiffeq==0.2.5`、`x-transformers==2.14.2` 和 `einx==0.3.0`。CUDA 多卡按混合样本分片，每个设备加载一个实例。

各模型在源测试集目录的 `postfilter_output/<模型>/` 下保存一份 `model_output/{audio/,outputs.csv}`，保留文件编号和预测槽位。`evaluations/<参考类型>/` 按数据集已生成的参考分别评分，共用同一份增强 FLAC。总体结果见 `overall.txt`，来源、权重和阶段状态见 `run.json`，运行进度见 `run.log`。同配置重跑会先校验增强音频，再补跑缺失的评估。设置 `limit` 可试跑前若干条混合样本，结果存入 `postfilter_output/smoke_<限额>/`。

`model_output/transcripts.csv` 保存 WER 或 CER 成功计算时的参考文本和 ASR 转录，每条样本和目标占一行。配对字段沿用 `target_mapping.csv`，`speaker_index` 对应数据集中原始的说话人序号。CER 默认关闭，开启后复用同一 ASR 转写，以归一化后去掉空格的字符计数。

逐目标指标与汇总按 PESQ、ESTOI、SDR 系列、SpkSim、WER、CER、SAR、SIR、DNSMOS 系列、UTMOS、NISQA、SRMR 排列。NISQA 仅报告总体 MOS，模型及其预处理保持不变。mixture 自动评估不报告 SDR、SDRi 和 CER，保留 SI-SDR 与 WER。WER 和 CER 分别按总编辑次数除以总参考词数或字符数汇总。`summary.txt` 保留四位小数，`overall.txt` 展示主模型总体结果，其中 ESTOI、WER 和 CER 使用百分数，带单位的信号指标标注 dB，数值保留两位小数。

[maintain_results.py](scripts/maintenance/maintain_results.py) 使用 `args` 预检或执行旧实验改名、报告迁移和临时清理，默认 `dry_run: true`。报告按指定 YAML 的 `metrics` 开关整理已有记录，缺失项列清单而不补算；旧 Large-v3 记为 `WER (%, whisper_large)`，Turbo 为 `WER (%, Whisper)`，Qwen 为 `WER (%, Qwen)`，原转录文本与计算来源保留。报告校验、计数和后处理总体汇总同步更新，运行中的结果延后处理。旧实验改名只调整目录分类与可变路径记录，不改冻结模型模块、源码或权重。

### 定向模型与旧版本参数

`models/dse/` 中每个模型文件都包含完整的端到端实现。当前 3D 提取入口使用标准逐层融合版 `SpatialNet_CORE_Lw.py`。普通 2D 和逐 DOA 分离入口分别使用 `JNF_CORE_ablation_v1.py` 和 `JNF_CORE_ablation.py`。选择消融时，在入口显式导入目标模型的 `CORE`（SCFusion 使用 `SCFusionJNF`），再填写该类的 `network_config`。原 `network` 字段仍用于实验命名。

| 原模型 | 新脚本及等效配置 |
| --- | --- |
| JNF 原版 / v1 | `JNF_CORE.py` 可复现原双分支结构。v1 的分支开关、DOA 编码和 FE 投影使用 `JNF_CORE_ablation.py`。旧 `ce_hidden_dim` 和 `num_blocks` 分别映射到两个 CE 分支的宽度和块数。 |
| JNF v2 / v3 | `JNF_CORE_ablation.py`。v2 默认 `condition_fusion_type: concat`、`use_lgm: false`、`tf_gca_mode: swapped_explicit`；v3 默认 `projection_groups: 4`，其他轻量选项按原配置填写。 |
| JNF v4 / v5 | v4 使用 `JNF_CORE_ablation_physics.py`，保留 `beam` 和 `phase_distance`。v5 使用 `JNF_CORE_ablation.py`，默认组合为 `spectral_input_type: ref_mag` 与 `tf_gca_mode: swapped_explicit`，可选 `ref_ri`。 |
| JNF v1/v5 Probe | `JNF_CORE_probe.py`，v1 使用默认的 `multi_ri` 和 `standard_folded`，v5 使用上表的参考麦频谱和 TF-GCA 配置。 |
| SpatialNet 原版 / v1 / v2 | `SpatialNet_CORE.py` 为仅 CE 注入 DOA 的标准版；v1/v2 使用 `SpatialNet_CORE_ablation.py`。v1 路径使用 TF-GCA 与 LGM；v2 的 FiLM 和 LGM 开关按原配置填写。 |
| SpatialNet v3 / v4 / v5 | `SpatialNet_CORE_Lw_ablation.py` 默认完整注入。v3 复现设置为 `spherical_order: 5`、`projection_groups: 1`、`tf_gca_mode: swapped_explicit`。v4 标准是 6 层、CE 64/64、主干宽度 128、前馈 256、全频压缩 4、投影分组 2；本地旧 v4 默认五阶球谐，当前标准默认七阶。v5 large 使用 `spectral_ce_hidden_dim: 96`、`ipd_ce_hidden_dim: 96`、`spatialnet_num_layers: 10`、`spatialnet_dim_hidden: 192`、`spatialnet_dim_ffn: 384`、`spatialnet_dim_squeeze: 16`，球谐阶数按原配置。 |
| SpatialNet Lw 消融 v3 | `SpatialNet_CORE_Lw_ablation_v3.py` 保留 CE 双分支的 LGM 和 FE 逐层 TF-GCA，移除 FE 中的 LGM。`use_lgm` 仅控制 CE。 |
| SpatialNet v3 Probe | `SpatialNet_CORE_Lw_probe.py`，复现旧配置时设 `spherical_order: 5`、`projection_groups: 1`、`tf_gca_mode: standard_folded`。新默认与标准逐层融合版一致。 |
| EaBNet v1 | `EaBNet_CORE_ablation.py`，v1 默认使用 `swapped_explicit`。匹配原标准版时使用 `standard_folded`、双分支、CE 宽度 32、无 FE 投影。 |
| TFGridNet v1 / SCFusion v1 | 分别用 `TFGridNet_CORE_ablation.py`、`SCFusion_JNF_ablation.py`。TFGridNet v1 默认 `swapped_explicit`。SCFusion v1 的原默认值可用 `spatial_feature_mode: none`、`use_band_split: false` 恢复，当前标准使用 `spin` 和 `true`。 |

逐层消融的 `doa_injection_depth: K` 给前 K 层使用真实方向条件。后续层用 `zero_condition` 保留融合块并传入零条件，或用 `remove` 移除融合块。3D Probe 保持六层，K 小于 6 时默认只训练底座。将 `probe.train_on_partial_doa` 设为 `true` 可继续训练 CE 和六层读出头。只有底座的实验推理和可视化选择 `output_names: [model]`。

3D Probe 的 `layer_fusion_share_start` 控制主干方向融合块的参数共享：默认 `null` 保持各层独立，`0` 表示全部保留层共享，`n` 表示第 n 层及后续保留层共享（层索引从 0 开始）。CE 分支和各 Probe 读出头保持独立；共享后仍保留每层自己的特征和 gate 观测。该选项不同于全频线性参数的 `spatialnet_full_share`。共享改变参数量，不减少各层前向的 MACs；加载旧独立底座权重时保持 `null`。

旧实验从 `codes/` 的冻结脚本继续运行。将旧模型用于新实验时，按上表设置等效模型，在新训练配置中填写 `runtime.init_checkpoint` 严格加载权重。相同权重与输入的对照不依赖不同版本的参数初始化顺序。

[SpatialNet_CORE_optimized.py](models/dse/SpatialNet_CORE_optimized.py) 与 [SpatialNet_CORE_Lw_optimized.py](models/dse/SpatialNet_CORE_Lw_optimized.py) 分别对应仅在 CE 注入方向条件和逐层注入的标准版。`CORE` 构造参数和权重键与各自原版一致，支持严格加载原权重，参数量和理论乘加次数（MACs）相同。CUDA 模型进入 `eval()` 并关闭梯度后默认联合编译 TF-GCA 与 LGM。通过 `set_inference_optimization()` 可选 `off`（原路径）、`layout`（优化布局，直接执行）和 `compile`（优化布局并联合编译）。训练、CPU 或开启梯度时沿用原路径。切换模式、加载权重或迁移设备与精度会释放模型的编译调用缓存。新输入形状可能触发重新编译，首调用耗时单列，编译失败会报告异常。

逐层版的 `layout/compile` 路径支持 `condition_fusion_type: tf_gca` 与 `tf_gca_mode: standard_folded` 的组合；其他融合配置使用 `off`。测速记录的峰值显存是该进程的已分配显存，包含同时驻留的三个对照实例及其缓存。

[benchmark_spatialnet_core.py](scripts/analysis/benchmark_spatialnet_core.py) 通过顶部 `args` 指定音频、方向、设备与计时次数。默认用同一真实六通道音频裁出 4 秒和 10 秒输入，对比原版、`layout` 和 `compile`。各组合先核对波形与预热，再交替计时 4 轮，每种模式合计 120 次。运行时输出进度，并在结果目录保存原始计时、汇总及核对记录。

### 空间响应分析

在 [扫描集合成配置](configs/data/cfg_synthesis_spatial_scan.yaml) 中填写目标 WAV、双源模式的干扰 WAV、裁剪区间与输出目录。在 [扫描集合成入口](data/generate_spatial_scan.py) 中运行配置。支持固定房间混响和无混响平面波，双源场景只扫水平干扰方向并包含同向点。生成的 `test/test.csv` 使用项目标准索引，`test/scan.json` 记录阵列几何、扫描变量、参考类型及声学条件。

| 实验 | 运行入口 | 配置 |
|---|---|---|
| 广义波束响应 | [analyze_beam_response.py](scripts/analysis/analyze_beam_response.py) | [cfg_beam_response.yaml](configs/analysis/cfg_beam_response.yaml) |
| 导向扫描 | [analyze_spatial_spectrum.py](scripts/analysis/analyze_spatial_spectrum.py) | [cfg_spatial_spectrum.yaml](configs/analysis/cfg_spatial_spectrum.yaml) |
| 空间模糊响应 | [analyze_spatial_ambiguity.py](scripts/analysis/analyze_spatial_ambiguity.py) | [cfg_spatial_ambiguity.yaml](configs/analysis/cfg_spatial_ambiguity.yaml) |

各配置填写已训练并冻结的二维或三维目标提取实验目录 `experiment_dir`。波束响应以 `signal.kind` 选择单频、线性调频、白噪声、纯净语音或带通纯净语音，并读取同名参数块。例如，`kind: lfm` 读取 `signal.lfm`。使用单源扫描集时将 `signal.kind` 设为 `dataset` 并填写 `input.csv_path`。

导向扫描填写任意标准测试集的 `input.csv_path` 和字符串 `input.sample_id`，三维模型可同时扫描方位与俯仰。空间模糊响应填写双源扫描集的 `input.csv_path`，三维模型的查询俯仰为 0°。

每次运行在实验目录的 `analysis/` 下发布独立结果，包括逐角度响应表、逐项语音指标、频域 NPZ 和图。增益相对于输入参考通道，空间模糊响应的分母包含目标和干扰。逐角度浮点增强 WAV 可通过 `save_wav` 开启。

### Probe 可视化

JNF 使用 [cfg_visualize_jnf_probe.yaml](configs/analysis/cfg_visualize_jnf_probe.yaml) 和 [二维入口](scripts/analysis/visualize_2D_probe.py)，SpatialNet 使用 [cfg_visualize_spatialnet_probe.yaml](configs/analysis/cfg_visualize_spatialnet_probe.yaml) 和 [三维入口](scripts/analysis/visualize_3D_probe.py)。填写实验目录、带参考的测试集 CSV 和字符串 `sample_ids`，编号须与当前 CSV 完全一致。

JNF 的 `individual.plots` 控制 gate、语谱图、掩码和总览，`paper.enabled/style` 单独控制论文合图。SpatialNet 的 `individual.plots` 控制 gate、语谱图和复谱误差，`overview.reconstruction` 与 `overview.gate_means` 分别控制所选重建输出和各块 gate 均值的总览。四头 TF-GCA 每块保存一张 2×2 逐头图和一张均值图。

在未设置 `CUDA_VISIBLE_DEVICES` 的环境中，将 `runtime.device` 设为 `cuda`、`gpu_ids` 设为 `[6, 7]`，可按样本原顺序连续分片到两张卡。绘图现场恢复同一底座和 Probe，不依赖已有的 Probe 音频或指标文件。

旧版 `cfg_visualize_probe.yaml` 仍可显式传入入口的 `config_path`。旧配置沿用历史绘图路径；新版配置遇到旧快照时使用当前绘图工具和冻结模型，带版本标记的新快照使用其冻结工具。新训练快照按 `workflow_kind` 保存对应 YAML 并登记可视化版本；实验目录、样本列表、CSV 和设备选择恢复为空白预设，避免继承本次手动运行设置。
