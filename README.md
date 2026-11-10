# CORE-DSE

原生 PyTorch 的离线数据合成、训练、全长推理和评估项目。训练入口直接导入 Model、Dataset、Loss、Task，公共循环放在 `utils/training/`。当前统一接口用于新实验，不提供构建期间中间格式的迁移或字段别名。

## 入口与配置

| 入口目录 | 配置目录 | 用途 |
|---|---|---|
| `scripts/training/` | `configs/training/` | 训练、Probe 训练和训练队列 |
| `scripts/inference/` | `configs/inference/` | 全长推理、Probe 推理和评估 |
| `scripts/visualization/` | `configs/visualization/` | 二维、三维 Probe 可视化 |
| `data/` | `configs/data/` | 离线数据合成 |

| `scripts/training/` 下的训练入口 | 默认绑定 | 数据默认值 |
|---|---|---|
| `train_2D.py` | JNF_CORE，二维提取 | 新 Normal，六麦 |
| `train_3D.py` | SpatialNet_CORE，三维提取 | 新 Harder，八麦 |
| `train_doa_separation.py` | SpatialNet_CORE，共享参数逐 DOA 查询 | 新 Harder，八麦 |
| `train_enhancement.py` | 无 DOA 增强，真实模型待接入 | 新统一 CSV |
| `train_separation.py` | 盲分离，真实模型待接入 | 新统一 CSV |
| `train_2D_probe.py` | JNF v1/v5，冻结 CE 的 CRM Probe | 新 Normal，六麦 |
| `train_3D_probe.py` | SpatialNet v3，逐层复频谱 Probe | 新 Harder，八麦 |

在脚本顶部 `args["config_path"]` 选择 `configs/training/cfg_train_*.yaml`，修改数据及输出路径后可直接在 VS Code 运行。增强和盲分离入口未导入真实模型时明确报错，不使用测试模型充当默认模型。

每项实验只读取一份完整 YAML，不使用 includes 或分层默认配置。顶层大类之间空一行；同文件字段可以通过 `${data_root}` 等引用。`exp_info` 支持多行自由描述，写入配置和启动日志。`network` 是自定义名称标签，允许不同于实际模型模块名；实际类和源码单独记录。组件及未知参数均明确校验。

入口 `main(config_path=None, overrides=None, replace_sections=None)` 支持队列覆盖：先整体替换指定配置节，再递归覆盖字段，最后展开变量并校验。入口的 `run()` 显式组装 Dataset、DataLoader、模型、Task、优化器和训练引擎。

默认250轮、每轮无放回抽取10,000条混合，训练和验证片段4秒、验证固定起点。有效全局 batch 为8，每卡微批量为2，累积次数自动推导；不能整除时报错。按监督目标数量分组，丢弃的尾样本单独记录。

Adam 默认峰值学习率1e-3、最低1e-6，前10%更新预热后余弦衰减；支持 AdamW 及显式 Plateau。调度只随优化器更新推进，累积结束后按范数3裁剪梯度。`updates` 指优化器更新数，吞吐单位为 mixture/s。

唯一根 seed 默认10，范围为 `[0,2^32)`。模型、采样、裁剪及 worker 使用明确的独立随机流。当前 `deterministic: false`，`tensorboard: true`、`auto_evaluate: true`；严格确定性可显式开启，不支持的算子会报错。默认模式不保证逐位复现。DDP 本机地址固定为127.0.0.1，通信端口由启动器选择空闲端口后传给所有 rank，不使用固定12353。

## 数据与任务契约

新合成 CSV 保留六列，路径相对 CSV 所在目录，列表采用严格 JSON：

| 字段 | 含义 |
|---|---|
| `sample_id` | split 内唯一编号 |
| `mixture_path` | 多通道混合音频路径 |
| `target_paths` | 有序的全部监督候选路径 |
| `speaker_doas_deg` | 与候选同序的 `[方位角,俯仰角]` 列表 |
| `num_speakers` | 实际场景人数，不含噪声 |
| `target_index` | 单目标任务选择的候选索引，合成默认0 |

方位角为 `[0,360)`，0°沿+Y、90°沿+X；俯仰角为 `[-90,90]`，二维合成为0。CSV 角度固定三位小数，详细元数据保留完整精度。

增强、提取、分离 Dataset 保持独立，共享元数据解析。增强只依赖样本和目标路径；提取还要求所选方向；逐 DOA 分离要求各目标方向；盲分离不依赖方向。各任务只读取所需列，不要求填入虚构方向或人数。场景人数未知时保留未知，不由候选数或监督数推断。

新读取器只接收显式路径，不支持 noisy→clean 推断、旧 references/doas、旧 source_doas_deg、Python 元组列表或字段别名。二维 Task 从统一角度对中取方位角，三维保留角度对。

样本字典使用 `sample_id`、`mixture[C,T]`、`targets[S,T]`、`valid_length`、`sample_rate`、`target_count`、`num_speakers`，必要时有 `speaker_doas_deg[S,2]`。组批后波形为 `[B,C,T]`、`[B,S,T]`，有效长度为 `valid_lengths[B]`；同一全局 batch 的 S 一致。Dataset 提供 `target_counts`、`set_epoch()`、`state_dict()`、`load_state_dict()`，不提供旧接口别名。

混合与所有目标共用裁剪起点，采样率、通道和长度必须一致。短音频可补齐组批长度，但 padding 不参与损失和指标。反射 STFT 的实际输入及有效目标必须满足各自最短长度；默认512点反射 padding 至少需要257点。全静音目标、NaN/Inf、数量错配明确失败，不删目标或截断输出。

增强、提取和逐 DOA 分离使用 `loss_hybrid.py` 的原 HybridLoss，数值定义保持不变。盲分离默认负 SI-SDR 的 PIT，支持1～5目标；训练指标复用损失排列。逐 DOA 固定配对，不使用 PIT。已知目标数模型显式声明 `forward(mixture, target_count=...)`；固定输出模型不接收该参数。

### 旧 Normal / Hard / Harder 数据

只有以下专用读取器解析真实旧数据，不移动音频或改写 CSV：

| 读取器 | 类名 | 旧必需列 |
|---|---|---|
| `dataloader_legacy_normal.py` | `LegacyNormalDataset` | filename、target_doa_deg |
| `dataloader_legacy_hard.py` | `LegacyHardDataset` | filename、num_speakers、target_doa_sph_deg |
| `dataloader_legacy_harder.py` | `LegacyHarderDataset` | 同 Hard，适用 v1/v2/v2 dry |

训练时将入口 Dataset 导入显式改为对应类，在同一 YAML 中配置旧 `data_path`、`csv_path` 和可选 `clean_path`。默认读取 noisy 同级 clean 的同名目标；只有这些专用类保留 `reference_channel` 等历史读取参数。

Normal/Hard 和 Harder v1 默认六麦；Harder v2/v2 dry 显式配置八麦，并同步模型通道数。旧数据只有单路 clean，不能直接用作全目标分离数据。旧表头完整列表见专用脚本的 `CSV_COLUMNS`。

## 实验、冻结与恢复

实验目录名为 `<trainer.exp_path>_YYYY-MM-DD-HHhMMmSSs`，同名拒绝覆盖。初始根目录只有 `config.yaml`、`checkpoints/`、`codes/`、`logs/`；执行推理后增加 `inference/`。

启动器先保存最终配置和源码，再从冻结目录的独立进程实际训练。快照只包含选定模型和必要本地依赖；源码使用 `code_sha256` 校验，记录 `code_root`、依赖、系统、GPU及索引身份，不复制音频、CSV或 Git 信息。所有冻结执行路径都检查非空清单、入口、路径范围和 SHA256。推理 YAML 可编辑，源码和原始训练配置保持冻结。

验证先在每条mixture内平均监督目标，再按mixture等权汇总。LOSS最低、PESQ最高、SI-SDR最高各保留前5，同分保留较早epoch；权重池保存三榜并集，最多15份。当前LOSS第一名使用 `best_model_epoch_XXX.tar`，其余候选使用 `model_epoch_XXX.tar`；同epoch只保留一份权重。最佳轮次变化时同步切换文件名和全部排名引用。PESQ参考资格固定，预测额外失败不进入该轮PESQ榜，不影响其他榜资格。

轻量权重保留 `model` 字段；优化器、调度、历史、排名、更新数及各 rank 随机/数据状态集中在 `progress.tar`。恢复以完整进度为准，修复排名、历史 CSV 和权重池，包括已经完成终轮的重启。只恢复完整 epoch，中途中断重跑未完成一轮。

`runtime.resume_path` 指向原实验；`runtime.init_checkpoint` 仅用于新实验初始化，两者互斥。权重严格加载，不翻译历史参数键。模型、Dataset/Task/Loss类、数据索引及规则、全局batch或调度定义变化须新建实验；设备、worker和数据根目录迁移经校验后允许调整。恢复使用原冻结代码，不覆盖快照。外部原始音频仍须保持可用且不变，索引校验不能还原已修改的数据。

同拓扑、严格确定性环境下可做逐值恢复对照；更换GPU数量不承诺逐位一致。终端、文本、CSV和可选TensorBoard共用轮次统计。非交互环境使用周期文本。

`scripts/training/schedule_training_queue.py` 顶部 args 配置 GPU 组和任务，默认 `dry_run: true`。任务的 `entry` 路径相对项目根目录，例如 `scripts/training/train_3D_probe.py`。任务依次执行训练、可选评估和下一项。已绑定实验的恢复使用实验 `codes/` 下的冻结入口和配置。任务语义改变时需要新的 name 或 state_dir。训练入口返回后最多等待子进程退出 60 秒，超时终止本任务进程树并报告失败。

## 全长推理与评估

普通和 Probe 推理入口位于 `scripts/inference/`，共用 `configs/inference/cfg_infer.yaml`。在项目入口填写 `experiment_dir`，相对路径以项目根目录为基准。从实验 `codes/` 运行时自动定位实验。实际模型来自冻结绑定，构造参数取自训练配置，并严格加载权重。`output_names` 默认只有 `model`，Probe 实验可显式选择其他读出结果。

每个测试集显式填写 `name`、`format` 和 `csv_path`。新数据使用 `format: unified`；真实旧数据选择 `legacy_normal`、`legacy_hard` 或 `legacy_harder`，可另外提供旧 `data_path/clean_path`。不自动猜格式或根据训练目录推测测试位置。

每卡固定batch=1，读取完整音频，不复用训练裁剪。默认使用LOSS第1名，也可指定榜单、名次或具体权重。预测落盘为PCM16，指标读取落盘波形。

| 模式 | 行为 |
|---|---|
| infer | 仅保存原始预测，可无参考，不执行PIT或参考指标 |
| infer_evaluate | 发布完整预测后执行评估 |
| evaluate | 指定 prediction_run 复用原始预测，不构造训练模型 |

原始 `outputs.csv` 使用 `prediction_index/prediction_count`，每个样本每路预测一行，不被PIT重写。它记录音频路径、采样率、长度和内容校验值；评估另写 `target_mapping.csv`，记录 `target_index→prediction_index`、目标路径和对应DOA。盲分离每次重新匹配，逐DOA固定配对。输出数量、音频、身份及排列均严格校验。

结果位于 `inference/<底座权重名>_outputs/<测试集名称>/`，目录不附加时间戳。测试集层保存 `config.yaml`、`run.json`、`run.log`、`summary.csv`、`summary.txt`；各输出分支保存 `audio/`、`outputs.csv`、`target_mapping.csv` 和 `metrics.csv`。普通实验只有 `model/`；JNF增加 `probe_ce/`，SpatialNet K6还可选择 `probe_layer_1/` 到 `probe_layer_6/`。分支是同一目标的不同读出，不进入PIT或相互平均。

同一底座、测试集和所选输出重跑时自动覆盖，其他测试集及未选择输出保留；同名结果的权重或输入身份不一致时明确失败。共享记录按输出保存当前配置和状态，汇总从所有保留分支重新生成。`prediction_run` 指向权重的 `_outputs` 根，`evaluate` 只更新所选分支的标注、映射和指标，保留原始音频与索引。

`run.json` 分别记录推理和评估状态。预测先完整发布，再计算指标；后续指标或汇总失败时，自动恢复只重做评估。成功的自动评估继续跳过；训练完成后更换测试集，通过手动推理入口运行。复评核验预测输入身份，参考标注及顺序单独记录，允许同一盲分离预测补标签或更换参考顺序后重新匹配。

默认指标包括SNR、SI-SNR、SDR、SI-SDR及改善量，PESQ、STOI、ESTOI、SIR/SAR，以及DNSMOS、NISQA、SRMR，均可单独关闭。定义保持现有实现。先逐目标、再逐混合平均；任一目标某项失败，该混合不进入该项均值。逐目标成功数不是最终均值分母。

DNSMOS/NISQA等共享权重放在 `utils/evaluation/pretrained/`，来源、许可和SHA见其README；运行不下载，快照不复制资源，可显式设置 `resources.root`。自动评估只在训练树退出后启动，沿用实际训练设备；评估失败保留训练成功。`utils/evaluation/validation_metrics.py`仅用于每轮轻量验证，完整离线指标在独立评估阶段计算。

## 两阶段Probe与现场观测

`train_2D_probe.py` 默认显式导入JNF v1；使用v5时修改顶部Model导入，继续使用同一份完整二维YAML。v5的 `spectral_input_type` 默认magnitude，也可显式选择real_imag；v1不接受该专属参数。`network`只用于命名，实际模型、Probe、Task、Loss及源码分别记录。

根 `trainer/optimizer/scheduler/loss` 描述主阶段，`probe` 节保存阶段二差异。主阶段默认250 epoch，Probe默认10 epoch，global batch和数据读取规则共用。主阶段完成后固定LOSS-best底座并冻结全部参数；Probe阶段保持底座eval，以真实有效长度的频谱计算MSE，padding不参与监督。

公共文件 `models/FeatureProbe.py` 提供两个类：`CRMProbe`使用1×1 Conv和Tanh预测压缩CRM；`ComplexSpectrumProbe`使用具名独立1×1 Conv直接预测clean复频谱实虚部，无激活函数。通道数和特征名由接入方提供，不绑定CE位置或固定层数。特征输入为 `[B,D,F,N]`，输出为 `[B,2,F,N]`，N为STFT帧数。

JNF保留原CRM目标、eps=1e-8和目标限制0.999；Probe推理解码前使用 `crm_decode_clip=0.999999`，完整模型的原生解码不增加裁剪。SpatialNet七头共享一次冻结底座前向，各自使用优化器、调度器和梯度裁剪，损失求和后反向；各头只保留自己的MSE-best。

```text
checkpoints/
├── workflow.json
├── stage1/
│   ├── best_model_epoch_XXX.tar
│   ├── model_epoch_XXX.tar
│   ├── rankings.json
│   └── progress.tar
└── stage2/
    ├── best_probe_ce_epoch_XXX.tar
    ├── best_probe_layer_1_epoch_XXX.tar  # 以下逐层权重仅SpatialNet K6有
    ├── ...
    ├── best_probe_layer_6_epoch_XXX.tar
    ├── rankings.json
    └── progress.tar
```

两阶段日志分别保存在 `logs/stage1/`、`logs/stage2/`，轮次独立计数。阶段二best只保存读出器和底座引用，完整进度保存全部头的优化、随机及数据状态。阶段转换或终轮保存中断后先修复已提交进度，再跳过完成阶段。自动评估在整个工作流完成后只运行 `model`；Probe质量评估通过手动入口选择，严格核验底座绑定。

SpatialNet的K只控制六层主干的DOA注入，CE前端始终使用正确DOA。K=0～6与zero_condition/remove由现有队列overrides指定；各配置从规范K6初始状态严格取得公共参数并记录身份。只有K6会继续训练七个Probe；其他K在主模型训练完成后结束。

`scripts/visualization/` 下的 `visualize_2D_probe.py` 和 `visualize_3D_probe.py` 共用 `configs/visualization/cfg_visualize_probe.yaml`，按字符串 sample_id 选择有参考样本。入口现场前向并捕获原生 gate、掩码或逐层重建，保存图片后释放张量。绘图结果位于 `visualization/<底座权重名>_plots/<测试集名称>/`，配置、运行记录和日志位于测试集层，每个样本的图片及来源信息放在 `sample_<sample_id>/`。重画只覆盖选中样本。

推理、绘图配置可编辑，源码在训练开始前一次冻结并严格校验；不按阶段追加Python文件。快照保存本次实际底座及公共Probe文件，不复制其他底座、原始数据或共享评估权重。

## 模型与官方行为

| 文件系列 | 模型主类 |
|---|---|
| JNF_CORE、SpatialNet_CORE、EaBNet_CORE及各版本 | CORE |
| TFGridNet_CORE_v1 | CORE |
| SCFusion_JNF及v1 | SCFusionJNF |
| SoundCompass_DSE | SoundCompassDSE |

模型文件名、版本和_probe后缀保留。SpatialNet的LinearGroup初始化保持[官方实现](https://github.com/Audio-WestlakeU/NBSS/blob/cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e/models/arch/base/linear_group.py)；JNF/SCFusion的CRM复数对数公式保持[JNF官方定义](https://github.com/sp-uhh/deep-non-linear-filter/blob/ddbd620d8e31f1e20bb93ef09bcf4c3f40063c7a/src/models/exp_enhancement.py)，现有常数也不调整。CRM端点可能非有限，框架报告阶段、模型和样本后停止，不裁剪公式输入。

SoundCompass保留既有六麦、STFT、单通道输出和DSE改编，主干遵循[已核对官方版本](https://github.com/ChoiShio/SoundCompass/blob/dc11183e621b00a253b6ef3541edcdb22995f95c/SoundCompass/src/models/deepasa/tse.py)。固定使用官方Mamba与FlashAttention，没有GRU、SDPA自动替代。需要在匹配PyTorch/CUDA的环境中，按[Mamba](https://github.com/state-spaces/mamba)和[FlashAttention](https://github.com/Dao-AILab/flash-attention)安装说明准备扩展；其他模型不需要这些扩展。

SoundCompass注意力内部沿用BF16，是通用FP32规则的明确例外，实际后端和精度写入实验信息。单头注意力按官方使用Identity，会移除旧单头输出投影参数；正常Mamba多头路径参数键和形状保持，GRU权重不迁移。评估时attention dropout为0；MambaFFN要求hidden_dim等于4倍emb_dim。

## 离线数据合成

| 入口（位于 `data/`） | 默认阵列与人数 | train / valid / test 条数 | 时长（秒） |
|---|---|---:|---:|
| `generate_normal.py` | A，固定 2 人 | 60000 / 1000 / 1000 | 10 / 10 / 10 |
| `generate_hard.py` | A，均匀 1～4 人 | 60000 / 1000 / 1000 | 10 / 10 / 10 |
| `generate_harder.py` | B，1～5 人，概率 5/25/25/25/20% | 100000 / 1000 / 1000 | 10 / 10 / 10 |
| `generate_2D.py` | A，固定 2 人 | 100000 / 1000 / 1000 | 4 / 4 / 10 |
| `generate_3D.py` | B，1～5 人，概率 5/25/25/25/20% | 100000 / 1000 / 1000 | 4 / 4 / 10 |

原三个场景入口通过脚本顶部 `args` 配置，发布音频和 DOA。通用二维和三维分别读取 `configs/data/cfg_synthesis_2D.yaml`、`configs/data/cfg_synthesis_3D.yaml`，另为三个划分生成注册语音和逐词文本。修改对应配置后可在 VS Code 直接运行。默认采样率 16 kHz，根种子为 0。

`array_id` 选择 A（六麦圆阵）、B（八麦矩形阵）或 `custom`（在 `microphone_positions_m` 提供各麦克风的三维坐标）。预设坐标和通道顺序定义在 `data/scene/array_presets.py`。

通用 YAML 前半部分填写公共参数，末尾的 `train`、`valid`、`test` 各自填写 `paths.speech_csvs`、`paths.alignment_index`、`dataset.sample_count`、`dataset.duration` 和混音电平。需要单独调整阵列、人数或房型时，在相应划分内按公共区相同的分组覆盖。仅生成测试集时设 `dataset.splits: [test]`，保留 `test` 节即可。相同测试配置下，独立生成与同时生成三划分使用相同的测试素材、注册配对和随机流。

原三个场景共用同一原始语音抽样规则，两个通用入口共用完整词抽样规则。相同来源参数、划分、编号及种子对应相同素材，场景重试沿用语音和注册计划。通用入口改变时长时按完整词重新处理末段。噪声按完整文件池固定 80/10/10 互斥划分，短噪声从固定起点循环并记录接缝。

先相对第0说话人在Mic0的完整混响设置逐人SIR和外部噪声SNR，再共同调整mixture/全部targets的RMS，最后共同保护全部通道及targets峰值。训练期望RMS在−35～−15dBFS连续均匀，验证/测试−25dBFS，峰值上限0.9。保护后实际RMS允许更低；不使用旧随机峰值或distance_aware。PCM16默认并回读检查。

Normal 和通用二维采用同高场景。Hard 的说话人俯仰在 ±45° 范围内抽取，点噪声方向覆盖全空间。Harder 和通用三维使用全球面与分类型房间。场景元数据记录 RT60 请求值。

`target_type` 支持 `dry`、`early_reb` 和 `both`，默认 `both`。两类参考分别保存到 `targets/dry/speaker_00/` 和 `targets/early_reb/speaker_00/` 等目录。dry 是保留对应到达时延与混音增益的干声。early_reb 是 Mic 0 的早期混响参考，默认窗口 50 ms。Normal 和 Hard 从共同起点截窗，Harder 从各说话人首个显著到达处截窗。混合和所有写出的参考共用限峰系数。主 CSV 在 `both` 模式指向 `early_reb`，单类型模式指向所选类型。

### 通用数据的注册语音和转写

在独立的 [Montreal Forced Aligner（MFA）环境](https://montreal-forced-aligner.readthedocs.io/en/stable/installation.html) 中，为每个选中划分运行 `data/audio/prepare_word_alignment.py`。填写语料根、划分、输出路径、MFA 可执行文件、词典和声学模型，也可导入已有 TextGrid 并填写生成时的版本。原 FLAC 及其同章 `*.trans.txt` 用于配对。将词级索引路径填入各划分的 `paths.alignment_index`，供合成进程读取。

每人默认预留 3 条独立原始录音，各取一个首尾在停顿处的连续 5 秒窗口。预留文件整条退出混合池。每条混合为各说话人固定一条注册引用。混合干声在完整词边界裁剪拼接，默认词边界留 10 ms，最后一个词留 50 ms 到达余量，干声末尾最多补零 250 ms。渲染后核验各麦的末词到达区间。

| 各划分新增输出 | 内容 |
|---|---|
| `enrollment/<speaker_id>/<enrollment_id>.wav` | 每个注册片段的单通道干声 |
| `enrollment.jsonl` | 注册 ID、说话人、相对路径、原句裁剪坐标、转写和词区间 |
| `annotations.jsonl` | 按样本与说话人顺序记录各类目标路径、注册引用、目标转写和词区间 |

词区间使用整数采样点，左闭右开。注册标注以注册 WAV 起点为零，目标标注以 Mic 0 参考 WAV 起点为零。dry 使用实际延迟，early_reb 使用首达映射。通过 `utils/data/dataloader_annotations.py` 中的 `AnnotationDataset` 显式读取带标注数据。向构造函数传入对应划分 CSV，可用 `target_type` 选择已生成的参考类型，省略时读取主 CSV 指定的参考。用 `get_sample(sample_id, speaker_index=...)` 读取单路，省略 `speaker_index` 可读取全路。现有音频训练继续使用同一份六列 CSV。

输出根只允许新建，内有 `generation_info.json`、`synthesis_metadata.jsonl`、`codes` 及选中划分。各划分保存对应的六列 CSV、`mixture/` 和已生成类型的 `targets/`。目录 `speaker_00` 等表示样本内的说话人顺序。元数据记录各类参考路径、全局参数、素材身份、源码校验及逐样本场景、片段、增益和回读质量。只有完整划分才发布最终 CSV。

实际合成先冻结入口、源码和展开配置，再从 `codes` 启动。直接运行冻结的 `reproduce.py` 会输出到原目录同级 `<原名>_reproduced`，同名目录拒绝覆盖。通用快照使用经校验的 `codes/config.yaml`，在外部调用 `reproduce.main(output_root=...)` 可另指定新输出目录。复现依赖相同外部音频、索引和声学后端。配置、阵列和素材身份记录在 `generation_info.json` 中。

## 验收环境

优先项目虚拟环境，否则Conda_AALab。验收代码和数据放在项目外，不保留测试文件或pyc。

通用合成在 Windows、Conda_AALab 和 pyroomacoustics 0.8.6 完成小规模验收，覆盖三种参考输出模式、A/B 与自定义阵列、1/2 个 worker、独立测试集及脱离原工程的快照复现。MFA 3.4.3 的短程实测使用 LibriSpeech 验证集的一位说话人，共 18 条录音全部取得对齐，12 条具有满足词边界的 5 秒注册窗口。预留其中 3 条后完成两条实际混合。本统计仅覆盖该短程样本。

本次Probe迁移在Windows、Conda_AALab、PyTorch 2.8.0+cu129和单张RTX 4080 Laptop上验收。普通JNF、JNF v1 Probe、JNF v5 Probe及八麦SpatialNet K6完成短程真实训练与自动评估；Probe实验均使用独立的两阶段进程。最终源码另跑一遍SpatialNet关键链路。每组23项指标中21项成功，SIR/SAR因单目标提取不适用而跳过。短程结果仅用于接口验收，不代表模型性能。

21个既有模型中20个SHA256未变；SpatialNet Probe仅抽出公共读出与推理适配组件，其初始化、前向和梯度对照一致。真实SpatialNet八输出、JNF现场绘图、选中分支覆盖与其他结果保留、只评估时不构造模型、预测完成后资源失败再复评均已验证。完整进度提交和排名发布故障、阶段恢复、CSV/TensorBoard修复及队列取消清理通过定向检查。

阶段二另用CPU确定性小模型对照连续2 epoch与epoch 1边界恢复，覆盖CRM单头、复频谱七头及两类调度器。Probe权重、Adam、调度计数、随机和数据状态、best权重及历史统计逐值一致，耗时字段除外；底座始终冻结。

此前框架基线还完成了JNF二维与八麦SpatialNet三维两轮训练、验证和终轮恢复，以及CPU三轮Dropout与随机裁剪的逐值恢复对照。模型、Adam、调度器和各轮loss与不中断结果一致。

新旧数据读取、1～5目标PIT、NOLA与短输入边界、HybridLoss数值/梯度、CSV/TensorBoard统计、冻结源码篡改和新增Python文件拒绝均通过。推理及自动评估验证了资源失败后连续复评、只复用原始预测、补标签及交换参考后的重新匹配。

PRA 0.8.6小规模合成覆盖三场景、6/8麦、自定义阵列、early/dry、点/弥散噪声及hybrid后端，验证only-test、共有说话人/时长前缀和同环境1/2 worker输出一致。未启动正式规模合成或长训练。

本机双进程Gloo原生报错 `makeDeviceForHostname(): unsupported gloo device`，DDP端到端及多卡GPU未验证通过。Mamba/FlashAttention未安装，SoundCompass仅完成明确依赖失败、官方结构及参数接口检查，未验证官方扩展实际前向和反向。不同平台或后端不承诺逐位一致。
