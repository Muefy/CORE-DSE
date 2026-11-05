# CORE-DSE 训练框架

原生 PyTorch 训练、全长推理与评估框架。模型、Dataset、损失由训练入口直接导入，公共循环集中在 `utils/training/`。模型文件统一放在 `models/` 根目录；CE 为粗提取器，FE 为精细增强器。

## 模型命名

| 文件系列 | 模型主类 | 说明 |
|---|---|---|
| `JNF_CORE*.py` | `CORE` | FT-JNF 系列，v4 为不含 CE 的特征融合消融模型 |
| `SpatialNet_CORE*.py` | `CORE` | SpatialNet 系列及逐层条件融合变体 |
| `EaBNet_CORE*.py` | `CORE` | EaBNet 系列 |
| `TFGridNet_CORE_v1.py` | `CORE` | TFGridNet 作为 FE 的模型 |
| `SCFusion_JNF*.py` | `SCFusionJNF` | SoundCompass 风格特征融合与 FT-JNF |
| `SoundCompass_DSE.py` | `SoundCompassDSE` | SoundCompass/DeepASA 的 DSE 改编 |

版本号和 `_probe` 后缀沿用迁移来源；同名文件采用功能更完整的迁移版本，并保留该迁移版本原有的默认参数。CORE 系列使用 `LGM`、`ConditionFusionBlock`、`CoarseExtractorBranch` 及对应的 CE/FE 参数名。JNF v4 和独立架构保留准确的特征融合、前端及主干术语。

内部成员改名会改变 `state_dict` 键和 Probe 捕获中的模块路径；模型文件不提供旧文件名、旧构造参数或旧权重键的兼容层。第三方来源说明和可选扩展回退机制保留。

## 运行与配置

使用项目虚拟环境，或 Conda_AALab；依赖见 `requirements.txt`。配置中的默认数据路径沿用服务器目录，正式运行前修改对应 YAML 的 `data_root`，并检查实验输出前缀。

| 入口 | 默认模型及用途 | 完整配置 |
|---|---|---|
| `train_2D.py` | JNF_CORE，二维目标提取 | `configs/cfg_train_2D.yaml` |
| `train_3D.py` | SpatialNet_CORE，三维目标提取 | `configs/cfg_train_3D.yaml` |
| `train_doa_separation.py` | SpatialNet_CORE，按各参考方向逐路提取 | `configs/cfg_train_doa_separation.yaml` |
| `train_enhancement.py` | 待接入无 DOA 增强模型 | `configs/cfg_train_enhancement.yaml` |
| `train_separation.py` | 待接入多路输出分离模型 | `configs/cfg_train_separation.yaml` |

在入口顶部的 `args["config_path"]` 选择实验 YAML，可直接用 VS Code 运行。增强和盲分离入口未绑定真实模型时提前报错。

每次实验只读取一份完整 YAML，不使用 `includes`，也不合并其他默认配置。模型、数据、损失、训练及运行参数都在该文件中；`data_root` 等同文件变量仍可通过 `${data_root}` 引用。YAML 顶层大类之间空一行。`exp_info` 支持多行自由描述，会保存到实际配置和启动日志，不影响目录命名。

`network` 紧随 `exp_info`，由用户手填非空名称，允许不同于模型模块名；`trainer.exp_path` 使用 `${network}` 命名实验。它只是名称标签，模型仍由入口直接导入，实际 module/class、源码和 SHA256 单独记录。`task` 仍由入口补齐并校验，`exp_info` 不自动改写。未知参数或缺少必填字段均明确报错。

入口的 `main()` 读取配置，再调用 `launch_training(run, config)`。`run()` 在 `training_process()` 上下文中显式创建数据、模型、损失和优化组件，再交给 `TrainingEngine` 执行公共循环。启动器负责单进程或多进程调度，上下文负责设备、随机种子与分布式进程组的初始化和释放。

默认250个 epoch，每个 epoch 无放回抽取10,000个 mixture，训练与验证均取4秒；验证固定起点。global batch size 为8，per-rank micro-batch size 为2，累积次数自动计算；不能整除进程数与 micro-batch size 的乘积时报错。按源数分组产生的尾样本会计入丢弃数量。训练阶段进度按 micro-batch step 计数，验证进度按 validation batch 计数；`updates` 记录 optimizer step 数，`throughput` 的单位为 mixture/s。

Adam 默认峰值学习率为1e-3，最低1e-6，按实际更新总数预热10%后余弦衰减。支持 AdamW；Plateau 需显式选择 `scheduler.type: plateau`，可补充 `factor`、`patience` 等参数。

`runtime` 统一配置设备、GPU编号、CPU进程数、worker、日志和恢复。`validation_batch_size` 已移到 `trainer`，与 `global_batch_size`、`micro_batch_size` 一起管理。仅暴露一个 `seed`，模型、抽样和裁剪使用固定规则管理的随机流。`tensorboard` 和 `auto_evaluate` 默认开启，`deterministic` 默认关闭；固定 seed 及断点中的 RNG 状态仍被保存。支持确定性算子的环境可以显式开启严格模式，本机 PyTorch 2.8 CUDA 的反射填充反向传播无确定性实现。默认模式不保证逐位复现。

## 数据、任务与损失

目录职责为 `configs/`、`models/`、`utils/{training,data,tasks,losses,inference,evaluation}/` 及独立的 `data_synthesis/`。文件名中的 dataloader、task、loss 分别表示数据读取、任务适配和损失。

旧格式提取 CSV 沿用 `filename` 和 `target_doa_deg`（二维）或 `target_doa_sph_deg`（三维）。默认读取 noisy 同级 clean 的同名参考；可配置 `clean_path`，多通道参考默认取0号通道。mixture与全部参考必须采样率、时长匹配，共用裁剪起点；短音频补零，但损失与指标只使用有效长度。

旧格式分离 CSV 使用以下列，列表可写成 JSON 或 Python 字面量；参考相对路径以 CSV 所在目录为基准：

| 列 | 示例及含义 |
|---|---|
| `filename` | `0001.wav`，相对于 noisy 目录 |
| `references` | `["clean_0/0001.wav", "clean_1/0001.wav"]`，全部参考源 |
| `doas` | `[[20, 0], [120, 10]]`，与参考同顺序，单位为度 |
| `num_speakers` | 可选；提供时必须与全部参考源数量一致 |

逐 DOA 分离必须提供方向；多参考源数据可通过 `data_synthesis/` 生成，统一六列 CSV 见下文。增强 CSV 也可使用同名 clean 配对，或通过 `reference_column` 指定参考路径列。

旧合成数据也提供可直接导入的专用读取器，无需移动音频或转换CSV：

| 专用脚本 | Dataset 类 | 旧CSV训练必需列 |
|---|---|---|
| `utils/data/dataloader_legacy_normal.py` | `LegacyNormalDataset` | `filename`、`target_doa_deg` |
| `utils/data/dataloader_legacy_hard.py` | `LegacyHardDataset` | `filename`、`num_speakers`、`target_doa_sph_deg` |
| `utils/data/dataloader_legacy_harder.py` | `LegacyHarderDataset` | 同Hard，适用v1、v2及v2 dry |

`data_path` 指向旧 `<split>/noisy/`，`csv_path` 指向 `<split>/<split>.csv`；默认读取同级 `clean/` 中CSV文件名完全相同的参考，也可显式设置 `clean_path`。各类的 `CSV_COLUMNS` 列出原生成脚本的完整表头；额外声学字段保留原样，单元素干扰元组及不适用的 `nan` 不影响目标读取。Normal使用二维方位角并固定场景人数为2；Hard/Harder使用三维目标方向和CSV中的实际人数，监督源数始终为1。

三个脚本顶部 `args` 用于直接运行时预览首条样本。用于训练时，将训练入口的Dataset导入改为相应专用类并继续使用训练YAML传参；例如二维选择 `LegacyNormalDataset as Dataset`，三维选择 `LegacyHardDataset as Dataset` 或 `LegacyHarderDataset as Dataset`。Normal/Hard及Harder v1默认6通道，Harder v2/v2 dry需设置 `num_channels=8`，模型通道数也须匹配。专用读取器不会裁掉通道、重新归一化或转换early/dry参考。

旧数据仅含一条目标clean，不能直接充当全源分离数据；新六列CSV继续使用公共Dataset，旧格式专用类会明确拒绝该格式。现有训练入口默认导入保持不变。

自定义 Dataset 提供 `source_counts`、`set_epoch()`、`state_dict()`、`load_state_dict()`。样本字典使用 `uid`、`noisy[C,T]`、`references[S,T]`、`length`、`sample_rate`、`source_count`，另可提供 `doa[S,D]` 和 `scene_speaker_count`。场景人数未知时保留空值，不能把单路监督当成单人场景。

任务输出统一为 `[B,S,T]`；固定对应任务先逐源计算，再平均每条mixture。盲分离按所选损失执行 PIT，指标复用该排列。支持单输入固定源数模型，也支持显式声明 `forward(noisy, source_count=S)` 的已知源数模型；不估计人数、不截断或补齐错误输出。

增强、提取、逐 DOA 分离默认原 HybridLoss；盲分离默认标准负 SI-SDR。更换模型或损失时，修改入口中的对应导入，以及该实验单个 YAML 内的 `network_config` 或 `loss` 参数；不需要修改其他预设文件。避免把 HybridLoss 参数带入其他损失。标准 SI-SNR、SI-SDR、STFT、多分辨率 STFT 和 PIT 各自独立。

验证按真实mixture 数汇总 LOSS、PESQ、SI-SDR，另存监督源数和场景人数分组。SI-SDR 默认去均值。PESQ 参考资格只依赖参考；预测计算额外失败会阻止该轮进入 PESQ 榜，并保留失败原因。真实参考的全静音片段明确报错。

## 检查点、续训与源码快照

实验名沿用 `<trainer.exp_path>_YYYY-MM-DD-HHhMMmSSs`，同名目录拒绝覆盖。训练创建实验时包含以下四项，运行推理后再增加 `inference/`：

```text
config.yaml
checkpoints/    # model_epoch_XXX.tar、rankings.json、progress.tar
codes/          # 训练及匹配推理入口、实际模型、必要源码、推理配置与实验信息
logs/           # train.log、history.csv、可选tensorboard/
```

LOSS最低、PESQ最高、SI-SDR最高各保留前5，三个榜单共享最多15份轻量权重，同分保留较早 epoch；最终 best 指向 LOSS 第一名。完整恢复状态集中在 `progress.tar`，只提交完整 epoch；保存失败后的恢复以该进度内的排名为准。

完整续训设置 `runtime.resume_path` 为原实验目录；新实验权重初始化使用 `runtime.init_checkpoint`，二者互斥。模型、损失、数据内容、global batch size、总轮数或调度改变时新建实验；更换设备、worker或迁移数据根目录允许经过校验后继续。

恢复时保留原配置和源码，按断点重建 CSV，并恢复各 rank 随机状态。源码校验不符会拒绝从当前版本续训；使用冻结组件及单独的续训配置调用启动器，保持原快照文件不变。同拓扑严格确定性可进行逐值恢复对照，更换拓扑不承诺逐位一致。

冻结入口默认读取实验根目录的完整 `config.yaml`，与普通入口一样只读取单个文件。快照只保存实际模型及必要本地源码；记录源码校验值、依赖环境和索引校验值，不复制 CSV、音频或 Git 信息。脱离原项目运行仍需外部原数据可用。

新实验另外冻结匹配任务的推理入口和 `codes/configs/cfg_infer.yaml`。实际模型导入由训练组件自动绑定；推理源码单独记录校验值，推理 YAML 可修改，不影响训练源码一致性检查。实验信息记录原项目和共享评估模型目录，DNSMOS、NISQA 权重不进入实验快照。历史实验不自动补装推理工具。

权重读取使用 `utils.training.checkpoint_manager` 的 `resolve_checkpoint()` 按榜单与名次定位，再由 `load_model_weights()` 严格加载；轻量权重保留 `model` 字段。旧权重可用于初始化，旧断点缺失的历史状态无法补回。

## 队列训练

`schedule_training_queue.py` 的顶部 `args` 定义固定 GPU 组、`state_dir` 和 `jobs`。每个任务填写稳定且唯一的 `name`、`entry`、`config_path`，可用 `overrides` 只修改差异，用 `replace_sections` 整体替换参数段。两项均为字典。配置会依次完成整节替换、字段递归覆盖和同文件引用展开，最后统一校验。原始 YAML 保持不变。

同类任务可以共享完整配置，不同任务可以调用不同入口。入口 `main()` 支持可选的配置路径和两类覆盖参数，不传参时仍读取顶部 `args`。例如，对 `network`、`data_root` 和 `optimizer.lr` 的覆盖会反映在本任务最终保存的完整配置中。

示例默认 `dry_run: true`，只预览任务，不启动训练；确认好任务与路径后设为 `false` 才会运行队列。GPU 分配以队列的 `gpu_ids` 为准，表示当前调度进程可见的 GPU 编号；子进程映射为自己的逻辑编号，并重新校验 global batch size 与 gradient accumulation。

队列逐个启动独立进程，前一个任务及其子进程退出后才启动下一个；某任务失败则停止后续任务。实验名称只使用 `exp_path` 和秒级时间戳，不追加任务名；同一秒同前缀目录存在时明确报错。

调度状态、任务启动日志与临时实际配置放在 `state_dir`，默认 `../../EXP_Results/schedules/queue_training/`；实验目录本身仍只有配置、checkpoints、codes、logs四项。重启时跳过定义未变的完成项；同任务名的定义改变时拒绝复用状态。

未完成任务有完整断点时，从原实验的 `config.yaml` 和冻结 `codes` 恢复，仅调整队列 GPU 映射与恢复路径；不把新默认值或字段位置套到旧实验。无完整断点时重新启动该任务。同一状态目录禁止多个调度器同时使用，仍存活的旧训练进程会阻止重复启动；主动中断会终止本队列的训练进程树并保留状态。

## 推理与自动评估

五个 `infer_*.py` 与对应 `train_*.py` 的任务一一对应，共用 `configs/cfg_infer.yaml`。在原项目入口运行时填写 `experiment_dir`，入口会启动该实验冻结的代码；直接运行实验 `codes` 中的推理入口时自动定位实验。模型构造参数取自训练完整配置，严格加载权重。增强与盲分离继续保留真实模型待接入提示。

训练前填写推理 YAML 的 `datasets`，每个测试集指定唯一 `name`。旧目录数据填写 `noisy_dir`、可选 `clean_dir` 和 `csv_path`，支持明确的文件名后缀替换；`root` 可作相对目录基准，不根据训练数据根目录猜测测试位置。未填写的采样率、通道、参考通道和方向维度沿用训练配置。

统一合成六列 CSV 可以仅填写 `csv_path`，`noisy_dir` 和 `clean_dir` 保持 null。读取 `sample_id`、`mixture_path`、`target_paths`、`source_doas_deg`、`num_speakers` 和 `target_index`：增强/提取选择指定目标，分离保留全部目标，二维任务只使用方位角。源路径相对 CSV 所在目录，参考与 DOA 顺序一致；不完整的新格式明确报错。合成和推理共用训练读取器的严格 JSON/角度解析规则。

| 配置 | 用法 |
|---|---|
| `mode: infer_evaluate` | 默认：保存预测后评估 |
| `mode: infer` | 仅保存预测，允许没有参考音频 |
| `mode: evaluate` | `prediction_run` 指向已有 run，重新评估，不加载增强/分离模型权重 |
| `checkpoint.metric/rank` | 默认 `loss/1`，可换为 `pesq` 或 `si_sdr` 榜及名次 |
| `checkpoint.file` | 显式权重文件，优先于榜单 |
| `resources.root` | 默认读取实验记录的原项目资源目录，搬迁后可显式覆盖 |

每张 GPU 固定 batch size=1，按完整 mixture 分配，不补零拼 batch、不切段。`runtime.gpu_ids` 表示父进程可见设备中的编号，多卡每卡独立进程，无需训练 DDP。各进程结果按原顺序归并，样本不重复、不遗漏。GPU 型号和浮点后端变化可能产生数值差异，不保证 WAV 逐字节相同。

预测保存为 PCM16 WAV，评估读取落盘后的波形。结果保存到实验根 `inference/<实际权重名>_YYYY-MM-DD-HHhMMmSSs/`；每个测试集有预测音频、预测清单及逐源指标 CSV，run 保存实际配置、日志和 CSV/TXT 汇总。同秒同名目录拒绝覆盖；重新评估建立新 run。

`runtime.auto_evaluate: true` 默认在全部目标 epoch 完成、完整断点提交且训练进程退出后，独立启动冻结推理入口。自动模式沿用最终训练实际使用的 GPU 组，CPU 训练则继续用 CPU；手动运行可另选设备。队列依次执行“训练→评估→下一任务”。设为 `false` 可关闭自动阶段，推理工具仍会冻结。

训练状态与评估状态分别记录。训练失败或取消不启动评估；评估失败保留训练成功及权重，队列确认子进程退出后继续。评估阶段取消后，恢复只重试未完成的评估，不重建训练模型、Dataset 或优化器；已成功评估跳过。仅恢复评估时原 GPU 不可用会明确失败，不静默换卡。测试路径和评估资源只在评估开始时预检，占位路径不会阻止训练。

指标按信号重建、感知可懂度、完整多源分离和无参考质量分类，支持单项开关。默认计算适用的 SNR/SNRi、SI-SNR/SI-SNRi、SDR/SDRi、SI-SDR/SI-SDRi、PESQ、STOI、ESTOI、SIR/SAR、DNSMOS四项、NISQA五项和SRMR。SI-SNR与所选去均值SI-SDR定义等价，保留两组列便于对照。盲分离按 SI-SDR 匹配一次，其他指标复用；逐 DOA 固定配对。SIR/SAR仅适用于完整多源参考且源数大于1的分离数据，无参考时只计算无参考指标。

指标逐源计算后平均到 mixture，再按 mixture 汇总，并报告源数分组。某源的某项失败时，该 mixture 不进入该项均值；其他指标继续，CSV保留失败原因及适用状态。输入损坏、缺少必要标注、资源缺失和结构错误终止该次评估。Libri/3D原指标定义保留，训练验证指标接口不变。本轮不包含识别评估或运行效率指标。

共享评估权重位于 `utils/evaluation/pretrained/`，来源、许可和SHA256见其中README。Git不包含权重；部署服务器时需复制该资源目录或显式配置共享位置。评估只读取本地文件，运行时不下载。依赖默认使用同时提供CPU provider的 `onnxruntime-gpu`；仅需CPU时可替换为同版本 `onnxruntime`，两者择一安装，`torchaudio`应与`torch`版本配套。

`utils/inference/` 负责配置、数据读取、模型前向、多卡进程及预测清单；`utils/evaluation/` 负责读取已保存的预测、源匹配、离线指标和结果汇总。训练每轮验证只使用 `validation_metrics.py` 中的轻量指标，完整离线指标由 `metric_suite.py` 调用；`evaluation_engine.py` 执行评估，`evaluation_output.py` 定义指标 CSV 字段并生成汇总。训练完成后的启动、设备继承和评估状态管理仍由 `utils/training/automatic_evaluation.py` 负责。

## 验证范围

已检查原 HybridLoss 数值与梯度、1～5源 PIT、同步裁剪、分组采样、检查点原子保存故障、日志恢复与源码快照。JNF二维和SpatialNet三维使用默认模型结构完成了2轮、1秒片段的 CUDA 短程验收，GPU验收显式关闭严格确定性；未启动正式长训练。

带 Dropout 的 CPU 短程实验中，中断续训与不中断训练的模型、Adam和调度器逐值一致。本机 Windows/PyTorch 的 Gloo 设备初始化报 `unsupported gloo device`，因此双进程端到端训练和多卡 GPU 尚未实测；启动器已验证能终止失败后的其余子进程。

## 离线数据合成

`data_synthesis/` 按 `audio/`、`scene/`、`acoustics/`、`mixing/`、`runtime/`、`output/` 分工，三个入口均可直接在 VS Code 运行。所有参数在入口顶部 `args` 中设置，不读取 YAML；`main(run_args=None)` 也可接收完整或部分参数字典。

| 入口 | 默认场景、阵列与人数 |
|---|---|
| `generate_normal.py` | 二维同高源、六麦圆阵、固定2人 |
| `generate_hard.py` | 三维角度采样、六麦圆阵、1～4人均匀 |
| `generate_harder.py` | 全球面及小中大房间、八麦矩形阵列、1～5人非均匀 |

每个入口都支持 `array_type` 选择六麦、八麦或 `custom` 坐标，`speaker_count` 填固定整数或闭区间，`speaker_probabilities` 可指定区间概率，`target_type` 选择 `early` 或 `dry`。Harder改为六麦early、八麦early或八麦dry即可覆盖原v1及v2的场景/标签配置。默认16 kHz、10秒，原数据索引继续只读；输出 `save_root` 必须不存在。

仅生成测试集时设置 `splits: ["test"]`，测试参数写入 `split_overrides["test"]`，测试条数在 `sample_counts["test"]` 修改。无需提供可用的训练、验证索引。三个入口以同一根seed、split和样本编号冻结原始语音与噪声；人数增加保留已有源，时长增加沿同一来源时间线延展，场景重试不重抽来源。原始片段记录内容SHA256；来源或规则改变时应重新核对记录。

噪声按完整文件池固定划分为互斥的train/valid/test，默认80/10/10，与执行哪些split无关。短噪声从固定起点循环，不补长段零、不默认平滑接缝。语句不足时继续拼接同一说话人的确定语句序列。

SIR按每个干扰人、SNR按外部噪声分别相对第0源完整混响Mic0设置。随后将mixture Mic0 RMS共同调整到期望电平：训练在−35～−15 dBFS连续均匀随机，验证/测试默认−25 dBFS；最后对全部混合通道及全部targets共同限制峰值0.9。保护触发时实测RMS允许低于期望。旧随机峰值和`distance_aware`分支已移除。默认PCM_16，另支持PCM_24、PCM_32、FLOAT、DOUBLE，并回读检查静音及量化误差。

各split包含 `mixture/`、`targets/speaker_00/` 等目录及 `train.csv`、`valid.csv` 或 `test.csv`。speaker编号只表示本条混合中的源顺序，第0源是默认提取目标。统一CSV只有以下六列：

| 字段 | 含义 |
|---|---|
| `sample_id` | split内唯一编号，固定六位 |
| `mixture_path` | 相对CSV目录的混合路径 |
| `target_paths` | 相对CSV目录的全源目标路径JSON列表 |
| `source_doas_deg` | 同序 `[方位角,俯仰角]` JSON列表 |
| `num_speakers` | 真实说话人数，不含噪声 |
| `target_index` | 提取目标索引，默认0 |

方位角为[0,360)，0°沿+Y、90°沿+X；俯仰角为[−90,90]，二维固定0。CSV角度固定三位小数，计算及详细元数据保留完整浮点精度。新CSV的路径全部显式给出，Dataset可省略 `data_path`；若旧配置仍传入noisy目录，也不会覆盖新格式的显式路径。提取/增强选 `target_index`，分离使用全部targets，二维读取方位角。旧CSV和noisy/clean配对继续兼容。使用八麦数据时同时配置Dataset的 `num_channels: 8` 和模型的 `n_channels: 8`。

数据集根目录的 `generation_info.json` 保存最终args、索引身份、源码校验值、依赖/后端环境及状态；`synthesis_metadata.jsonl` 按split与sample_id记录片段来源、完整精度场景、请求RT60、各级增益、SIR/SNR及写入后电平。请求RT60不等于测量值。early保留各策略原窗口定义，dry保留相对到达时延和原幅度定义；切换监督类型可能通过共同峰值保护改变mixture整体幅度。

`codes/` 冻结实际入口及可达本地模块，另保存携带最终args的 `reproduce.py` 和实际依赖版本。复现时将该脚本的 `save_root` 改为新目录，外部语料保持可用，即可脱离原项目运行；不复制原始音频或记录Git信息。源码、后端或输入变化时不承诺逐位相同。合成失败会记录状态并结束其他worker，未完整生成的split不会发布CSV，不提供覆盖或续生成。
