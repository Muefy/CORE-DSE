# CORE-DSE

原生 PyTorch 的离线数据合成、训练、全长推理和评估项目。训练入口直接导入 Model、Dataset、Loss、Task，公共循环放在 `utils/training/`。当前统一接口用于新实验，不提供构建期间中间格式的迁移或字段别名。

## 入口与配置

| 训练入口 | 默认绑定 | 数据默认值 |
|---|---|---|
| `train_2D.py` | JNF_CORE，二维提取 | 新 Normal，六麦 |
| `train_3D.py` | SpatialNet_CORE，三维提取 | 新 Harder，八麦 |
| `train_doa_separation.py` | SpatialNet_CORE，共享参数逐 DOA 查询 | 新 Harder，八麦 |
| `train_enhancement.py` | 无 DOA 增强，真实模型待接入 | 新统一 CSV |
| `train_separation.py` | 盲分离，真实模型待接入 | 新统一 CSV |

在脚本顶部 `args["config_path"]` 选择 `configs/cfg_train_*.yaml`，修改数据及输出路径后可直接在 VS Code 运行。增强和盲分离入口未导入真实模型时明确报错，不使用测试模型充当默认模型。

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

验证先在每条混合内平均监督目标，再按混合等权汇总。LOSS最低、PESQ最高、SI-SDR最高各保留前5，同分保留较早epoch；权重池保存三榜并集，最多15份。最终 best 指向 LOSS 第一名。PESQ参考资格固定，预测额外失败不进入该轮PESQ榜，不影响其他榜资格。

轻量权重保留 `model` 字段；优化器、调度、历史、排名、更新数及各 rank 随机/数据状态集中在 `progress.tar`。恢复以完整进度为准，修复排名、历史 CSV 和权重池，包括已经完成终轮的重启。只恢复完整 epoch，中途中断重跑未完成一轮。

`runtime.resume_path` 指向原实验；`runtime.init_checkpoint` 仅用于新实验初始化，两者互斥。权重严格加载，不翻译历史参数键。模型、Dataset/Task/Loss类、数据索引及规则、全局batch或调度定义变化须新建实验；设备、worker和数据根目录迁移经校验后允许调整。恢复使用原冻结代码，不覆盖快照。外部原始音频仍须保持可用且不变，索引校验不能还原已修改的数据。

同拓扑、严格确定性环境下可做逐值恢复对照；更换GPU数量不承诺逐位一致。终端、文本、CSV和可选TensorBoard共用轮次统计。非交互环境使用周期文本。

`schedule_training_queue.py` 顶部 args 配置GPU组和任务，默认 `dry_run: true`。任务依次执行训练→可选评估→下一项。已绑定实验的恢复使用冻结入口和配置，原工作区改注释不阻止恢复；任务语义改变需新name或state_dir。训练入口返回后最多等待子进程退出60秒，超时终止本任务进程树并失败，不继续队列。

## 全长推理与评估

五个 `infer_*.py` 与训练任务一一对应，使用一份 `configs/cfg_infer.yaml`。项目入口填写 `experiment_dir`；实验 codes 内运行时自动定位实验。实际模型来自冻结绑定，构造参数取自训练配置，严格加载权重。

每个测试集显式填写 `name`、`format` 和 `csv_path`。新数据使用 `format: unified`；真实旧数据选择 `legacy_normal`、`legacy_hard` 或 `legacy_harder`，可另外提供旧 `data_path/clean_path`。不自动猜格式或根据训练目录推测测试位置。

每卡固定batch=1，读取完整音频，不复用训练裁剪。默认使用LOSS第1名，也可指定榜单、名次或具体权重。预测落盘为PCM16，指标读取落盘波形。

| 模式 | 行为 |
|---|---|
| infer | 仅保存原始预测，可无参考，不执行PIT或参考指标 |
| infer_evaluate | 发布完整预测后执行评估 |
| evaluate | 指定 prediction_run 复用原始预测，不构造训练模型 |

原始 `predictions.csv` 使用 `prediction_index/prediction_count`，不被PIT重写。评估另写 `target_mapping.csv`，记录 `target_index→prediction_index`、目标路径和对应DOA；盲分离每次重新匹配，逐DOA固定配对。输出数量、音频、身份及排列均严格校验。

`run.json` 分别记录推理和评估状态。预测完整而后续指标或汇总失败时，自动恢复只重做评估。成功的自动评估继续跳过；训练完成后更换测试集，直接运行推理入口建立新run。复评核验预测输入身份，参考标注及顺序单独记录，允许同一盲分离预测补标签或更换参考顺序后重新匹配。

默认指标包括SNR、SI-SNR、SDR、SI-SDR及改善量，PESQ、STOI、ESTOI、SIR/SAR，以及DNSMOS、NISQA、SRMR，均可单独关闭。定义保持现有实现。先逐目标、再逐混合平均；任一目标某项失败，该混合不进入该项均值。逐目标成功数不是最终均值分母。

DNSMOS/NISQA等共享权重放在 `utils/evaluation/pretrained/`，来源、许可和SHA见其README；运行不下载，快照不复制资源，可显式设置 `resources.root`。自动评估只在训练树退出后启动，沿用实际训练设备；评估失败保留训练成功。`utils/evaluation/validation_metrics.py`仅用于每轮轻量验证，完整离线指标在独立评估阶段计算。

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

三个 `data_synthesis/generate_*.py` 顶部 args 包含全部参数，无YAML或用户命令行参数。功能按 audio、scene、acoustics、mixing、runtime、output 目录划分。

| 入口 | 默认阵列、人数、数量 |
|---|---|
| Normal | 六麦，固定2人，60000/1000/1000 |
| Hard | 六麦，1～4人均匀，60000/1000/1000 |
| Harder | 八麦，1～5人概率5/25/25/25/20%，100000/1000/1000 |

都支持六麦、八麦、自定义阵列，固定或随机人数，early/dry；默认16kHz、10秒、seed0。仅测试设置 `splits: ["test"]`，各split参数通过 `split_overrides` 覆盖，来源身份项保持公共。无需可用训练/验证语音路径。

随机规则版本化，来源使用audio_plan，人物使用speaker，监督波形使用target，源码使用code。三入口及only-test共享同一原始来源规则；人数增加保留共有说话人，时长增加延展同一时间线；场景重试不重抽来源或人数。噪声按完整文件池固定80/10/10互斥划分，短噪声固定起点循环，记录接缝，不插入静音或默认平滑。

先相对第0说话人在Mic0的完整混响设置逐人SIR和外部噪声SNR，再共同调整mixture/全部targets的RMS，最后共同保护全部通道及targets峰值。训练期望RMS在−35～−15dBFS连续均匀，验证/测试−25dBFS，峰值上限0.9。保护后实际RMS允许更低；不使用旧随机峰值或distance_aware。PCM16默认并回读检查。

Normal保持二维同高，Hard保持旧三维，Harder保持全球面与分类型房间。early默认50ms：Normal/Hard共同起点窗口，Harder逐人首个显著到达取窗；dry保持对应到达时延与混音增益。RT60请求值与实测值分开，不把请求值标作实测。

输出根只允许新建，内有generation_info.json、synthesis_metadata.jsonl、codes及选中split。各split保存train/valid/test.csv、mixture和targets/speaker_00等。speaker编号仅表示单条混合内顺序，不是跨样本身份。保存全局参数、环境、索引/划分身份、源码校验及逐样本完整精度场景、音频片段、增益、重试和回读质量。输入属性变化或确定性错误立即失败；失败split不发布最终CSV，无覆盖或续生成功能。

实际合成先冻结，再从codes启动。冻结reproduce.py直接运行时默认输出到原目录同级 `<原名>_reproduced`，存在即拒绝；不要修改冻结代码。自定义路径时，在快照外的小脚本导入reproduce.main(run_args=完整args)传入新save_root，原始参数仍保存在generation_info。复现依赖相同外部音频、索引和后端，不承诺跨平台逐文件一致。

## 验收环境

优先项目虚拟环境，否则Conda_AALab。验收代码和数据放在项目外，不保留测试文件或pyc。

本轮在Windows、Conda_AALab、PyTorch 2.8.0+cu129和单张RTX 4080 Laptop上完成JNF二维与八麦SpatialNet三维两轮短程训练、验证和终轮恢复；20个未修改模型的同权重、同输入CPU前向逐值一致。CPU三轮Dropout与随机裁剪实验中，完整epoch恢复及未提交轮重跑的模型、Adam、调度器和各轮loss与不中断对照逐值一致。排名发布失败、进度提交失败、孤儿权重清理、终轮CSV自愈、独立快照运行及队列退出均已验证。

新旧数据读取、1～5目标PIT、NOLA与短输入边界、HybridLoss数值/梯度、CSV/TensorBoard统计、冻结源码篡改和新增Python文件拒绝均通过。推理及自动评估验证了资源失败后连续复评、只复用原始预测、补标签及交换参考后的重新匹配。

PRA 0.8.6小规模合成覆盖三场景、6/8麦、自定义阵列、early/dry、点/弥散噪声及hybrid后端，验证only-test、共有说话人/时长前缀和同环境1/2 worker输出一致。未启动正式规模合成或长训练。

本机双进程Gloo原生报错 `makeDeviceForHostname(): unsupported gloo device`，DDP端到端及多卡GPU未验证通过。Mamba/FlashAttention未安装，SoundCompass仅完成明确依赖失败、官方结构及参数接口检查，未验证官方扩展实际前向和反向。不同平台或后端不承诺逐位一致。
