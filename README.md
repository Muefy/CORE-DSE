# CORE-DSE 训练框架

原生 PyTorch 训练与验证框架。模型、Dataset、损失由入口直接导入，公共循环集中在 `utils/training/`。模型文件统一放在 `models/` 根目录；CE 为粗提取器，FE 为精细增强器。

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

源 YAML 无需填写 `network` 和 `task`。加载器根据入口实际导入的模型和绑定任务自动补齐，再展开 `${network}` 等引用，保存的完整 `config.yaml` 会保留这两项元数据。读取冻结配置时会校验它们与实际入口是否一致；未知参数或缺少必填字段均明确报错。

入口的 `main()` 读取配置，再调用 `launch_training(run, config)`。`run()` 在 `training_process()` 上下文中显式创建数据、模型、损失和优化组件，再交给 `TrainingEngine` 执行公共循环。启动器负责单进程或多进程调度，上下文负责设备、随机种子与分布式进程组的初始化和释放。

默认250轮，每轮无放回抽取10,000条，训练与验证均取4秒；验证固定起点。全局 batch 为8，每卡微批量为2，累积次数自动计算；不能整除进程数与微批量的乘积时报错。按源数分组产生的尾样本会计入丢弃数量。

Adam 默认峰值学习率为1e-3，最低1e-6，按实际更新总数预热10%后余弦衰减。支持 AdamW；Plateau 需显式选择 `scheduler.type: plateau`，可补充 `factor`、`patience` 等参数。

`runtime` 统一配置设备、GPU编号、CPU进程数、worker、日志和恢复。仅暴露一个 `seed`，模型、抽样和裁剪使用固定规则管理的随机流。严格确定性默认开启；本机 PyTorch 2.8 CUDA 的反射填充反向传播无确定性实现，实际报错为 `reflection_pad1d_backward_out_cuda`。使用该环境训练时可显式设置 `runtime.deterministic: false`，此时不保证逐位复现。

## 数据、任务与损失

目录职责为 `configs/`、`models/`、`utils/{training,data,tasks,losses,metrics}/`。文件名中的 dataloader、task、loss 分别表示数据读取、任务适配和损失。

提取 CSV 沿用 `filename` 和 `target_doa_deg`（二维）或 `target_doa_sph_deg`（三维）。默认读取 noisy 同级 clean 的同名参考；可配置 `clean_path`，多通道参考默认取0号通道。混合与全部参考必须采样率、时长匹配，共用裁剪起点；短音频补零，但损失与指标只使用有效长度。

分离 CSV 使用以下列，列表可写成 JSON 或 Python 字面量；参考相对路径以 CSV 所在目录为基准：

| 列 | 示例及含义 |
|---|---|
| `filename` | `0001.wav`，相对于 noisy 目录 |
| `references` | `["clean_0/0001.wav", "clean_1/0001.wav"]`，全部参考源 |
| `doas` | `[[20, 0], [120, 10]]`，与参考同顺序，单位为度 |
| `num_speakers` | 可选；提供时必须与全部参考源数量一致 |

逐 DOA 分离必须提供方向；首版不生成这些多参考源数据。增强 CSV 可使用同名 clean 配对，或通过 `reference_column` 指定参考路径列。

自定义 Dataset 提供 `source_counts`、`set_epoch()`、`state_dict()`、`load_state_dict()`。样本字典使用 `uid`、`noisy[C,T]`、`references[S,T]`、`length`、`sample_rate`、`source_count`，另可提供 `doa[S,D]` 和 `scene_speaker_count`。场景人数未知时保留空值，不能把单路监督当成单人场景。

任务输出统一为 `[B,S,T]`；固定对应任务先逐源计算，再平均每条混合。盲分离按所选损失执行 PIT，指标复用该排列。支持单输入固定源数模型，也支持显式声明 `forward(noisy, source_count=S)` 的已知源数模型；不估计人数、不截断或补齐错误输出。

增强、提取、逐 DOA 分离默认原 HybridLoss；盲分离默认标准负 SI-SDR。更换模型或损失时，修改入口中的对应导入，以及该实验单个 YAML 内的 `network_config` 或 `loss` 参数；不需要修改其他预设文件。避免把 HybridLoss 参数带入其他损失。标准 SI-SNR、SI-SDR、STFT、多分辨率 STFT 和 PIT 各自独立。

验证按真实混合条数汇总 LOSS、PESQ、SI-SDR，另存监督源数和场景人数分组。SI-SDR 默认去均值。PESQ 参考资格只依赖参考；预测计算额外失败会阻止该轮进入 PESQ 榜，并保留失败原因。真实参考的全静音片段明确报错。

## 检查点、续训与源码快照

实验名沿用 `<trainer.exp_path>_YYYY-MM-DD-HHhMMm`，同名目录拒绝覆盖。每个实验顶层只有：

```text
config.yaml
checkpoints/    # model_epoch_XXX.tar、rankings.json、progress.tar
codes/          # 本次入口、实际模型、必要utils、requirements、experiment_info.json
logs/           # train.log、history.csv、可选tensorboard/
```

LOSS最低、PESQ最高、SI-SDR最高各保留前5，三个榜单共享最多15份轻量权重，同分保留较早 epoch；最终 best 指向 LOSS 第一名。完整恢复状态集中在 `progress.tar`，只提交完整 epoch；保存失败后的恢复以该进度内的排名为准。

完整续训设置 `runtime.resume_path` 为原实验目录；新实验权重初始化使用 `runtime.init_checkpoint`，二者互斥。模型、损失、数据内容、全局 batch、总轮数或调度改变时新建实验；更换设备、worker或迁移数据根目录允许经过校验后继续。

恢复时保留原配置和源码，按断点重建 CSV，并恢复各 rank 随机状态。源码校验不符会拒绝从当前版本续训；使用冻结组件及单独的续训配置调用启动器，保持原快照文件不变。同拓扑严格确定性可进行逐值恢复对照，更换拓扑不承诺逐位一致。

冻结入口默认读取实验根目录的完整 `config.yaml`，与普通入口一样只读取单个文件。快照只保存实际模型及必要本地源码；记录源码校验值、依赖环境和索引校验值，不复制 CSV、音频或 Git 信息。脱离原项目运行仍需外部原数据可用。

权重读取使用 `utils.training.checkpoint_manager` 的 `resolve_checkpoint()` 按榜单与名次定位，再由 `load_model_weights()` 严格加载；轻量权重保留 `model` 字段。旧权重可用于初始化，旧断点缺失的历史状态无法补回。

## 验证范围

已检查原 HybridLoss 数值与梯度、1～5源 PIT、同步裁剪、分组采样、检查点原子保存故障、日志恢复与源码快照。JNF二维和SpatialNet三维使用默认模型结构完成了2轮、1秒片段的 CUDA 短程验收，GPU验收显式关闭严格确定性；未启动正式长训练。

带 Dropout 的 CPU 短程实验中，中断续训与不中断训练的模型、Adam和调度器逐值一致。本机 Windows/PyTorch 的 Gloo 设备初始化报 `unsupported gloo device`，因此双进程端到端训练和多卡 GPU 尚未实测；启动器已验证能终止失败后的其余子进程。
