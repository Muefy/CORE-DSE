# CORE-DSE 脚本说明

CE 为粗提取器，FE 为精细增强器；所有模型的主类均为 `CORE`。

## 模型区别（models）

| 脚本 | FE | 主要用途与区别 |
| --- | --- | --- |
| `models/JNF_CORE.py` | FT-JNF | 基础版本：频谱、空间双分支 CE 后接 FT-JNF。 |
| `models/SpatialNet_CORE.py` | SpatialNet | 基础版本：双分支 CE 后接 SpatialNet，FE 内不额外注入方向条件。 |
| `models/EaBNet_CORE.py` | EaBNet | 使用 EaBNet 进行增强，支持 MIMO/MISO 输出、LSTM/CNN 波束形成头和因果控制。 |
| `models/JNF_CORE_v1.py` | FT-JNF | 消融版本：支持分支关闭或旁路、独立分支宽度、多种编码与卷积、TF-GCA 模式及 FE 输入投影。 |
| `models/SpatialNet_CORE_v3.py` | SpatialNet | 升级版本：在 FE 的每个 SpatialNetLayer 中额外融合方向条件；条件融合固定为 TF-GCA，支持 LGM 开关及分支消融。 |

前三个基础版本固定使用 `T-GConv` 和球谐编码；CE 每分支默认通道数分别为 64、64、32。

两个扩展版本保留模式选择：`JNF_CORE_v1.py` 默认使用 `SwiGLU`、`swapped_explicit`；`SpatialNet_CORE_v3.py` 默认使用 `T-GConv`、`standard_folded`。因此，JNF 消融版本的默认配置与基础版本不同。

## 训练与推理

| 脚本 | 功能 |
| --- | --- |
| `train_2D.py` | 二维方向条件训练，当前使用 `JNF_CORE`。 |
| `train_3D.py` | 三维方向条件训练，当前使用 `SpatialNet_CORE`。 |
| `infer_evaluate_2D.py` | 使用 `JNF_CORE` 推理并评估二维数据。 |
| `infer_evaluate_3D.py` | 使用 `SpatialNet_CORE` 推理并评估三维数据。 |

## 数据与工具

| 脚本 | 功能 |
| --- | --- |
| `utils/dataloader_2D.py` | 加载带目标方位角标注的音频样本。 |
| `utils/dataloader_3D.py` | 加载带目标方位角、仰角标注的音频样本。 |
| `utils/loss_factory.py` | 混合损失及单尺度、多分辨率 STFT 损失。 |
| `utils/scheduler.py` | 线性预热与余弦退火学习率调度。 |
| `utils/distributed_utils.py` | 分布式进程管理与数值归约。 |
| `utils/evaluation/calculate_intrusive_torchmetrics.py` | 批量计算有参考指标及相对带噪输入的改善量，供推理脚本调用。 |
| `utils/evaluation/calculate_intrusive.py` | 独立批量计算 SDR、SI-SNR、PESQ、ESTOI。 |
| `utils/evaluation/calculate_dnsmos.py` | 批量计算 DNSMOS，供推理脚本调用。 |

配置：`configs/cfg_train.yaml` 用于训练；`configs/cfg_infer.yaml` 指定推理使用的实验目录与检查点。各模型可共用一个配置文件`configs/cfg_train.yaml`，其中注释掉的内容为 SpatialNet-CORE 的默认训练配置
