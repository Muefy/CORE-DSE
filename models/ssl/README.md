# ArrayB 的独立声源定位与定向提取

两套入口分别训练 IPDNet2 和 SpatialNet-CORE。修改卡号前先核对空闲设备和全局批量。可以复制完整 YAML 为同目录下的 *.local.yaml 并在入口选择，也可调用 main(overrides=...) 覆盖运行字段。模型、数据和训练条件以实验目录内的代码与配置为准。

## 独立训练

| 任务 | 入口 | 默认配置 |
| --- | --- | --- |
| 定位 | [train_IPDNet2_ArrayB.py](../../scripts/training/train_IPDNet2_ArrayB.py) | [cfg_train_IPDNet2_ArrayB.yaml](../../configs/training/cfg_train_IPDNet2_ArrayB.yaml) |
| 三维目标提取 | [train_3D_ArrayB.py](../../scripts/training/train_3D_ArrayB.py) | [cfg_train_3D_ArrayB.yaml](../../configs/training/cfg_train_3D_ArrayB.yaml) |

数据来自 Hard_3D_ArrayB，16 kHz、8 通道，取每条混合语音的前 4 秒。定位侧不读参考语音。提取侧读取 target_index 指向的 early_reb 参考和带符号的目标方向。两项任务均从头开始，分别生成实验目录。

### IPDNet2

- [IPDNet2.py](IPDNet2.py) 保留 Joint_Task 的主干和参数名。大模型取 variant 为 large。head 为 dpipd 时输出 [B,T,K,C−1,F,2]，v2_1 和 v2_2 输出 [B,T,K,128] 的七阶球谐系数。输入波形是 [B,采样点,C]，与提取模型的 [B,C,采样点] 不同。默认 4 秒对应 50 个输出帧，F 为去掉直流的 256 个频点。
- CUDA 环境需安装匹配的 mamba-ssm。已在 PyTorch 2.8、mamba-ssm 2.2.6.post3、causal-conv1d 1.4.0 上用 use_fast_path=false 验证。该组合的融合路径缺少 causal_conv1d.cpp_functions，默认使用官方分步 CUDA 路径。定位不需要 SoundCompass 的 FlashAttention 模块。
- [dataloader_localization.py](../../utils/data/dataloader_localization.py) 按 split 和 sample_id 关联 CSV 与 synthesis_metadata.jsonl，以阵心为原点平移声源和麦克风坐标，保留真实距离与通道顺序。坐标及角度逐一核验。一个样本内所有说话人在每帧都有定位监督，没有引入逐帧说话人活动标注。
- [loss_localization.py](../../utils/losses/loss_localization.py) 用声源到各麦的近场路程差构造 X0 乘以 Xm 共轭的相位标签，逐帧做排列不变训练。空槽目标是搜索网格模板的均值。评测用远场模板做 1° 网格匹配，按 1–5° 球面容差计算命中，平均角度误差只统计 5° 内的命中。另提供 SHLoss 和已知目标身份时的可微查询接口。
- 原四槽配置使用 0–60° 折叠俯仰，ArrayB 训练集有 20,096 条五人混合，42,702 个声源的绝对俯仰超过 60°。新配置用五槽、0–90°，会同时改变输出头和空槽模板。原四槽检查点须按旧结构严格加载。v1 独立预训练读 model，联合检查点只读 ipd。配置里的 checkpoint_blocks 是反向传播重算层数。
- 独立入口只训练 DP-IPD。参数参考原定位实验，预热 25,000 步，随后余弦衰减 225,000 步。AdamW、BF16、全局批量 9、每卡微批量 3、默认 3 卡，每轮 11,250 条、1,250 次更新，共 200 轮。若改为 1 卡会自动累积梯度。与上游旧实验的区别还包括随机初始化、固定前 4 秒和完整验证集。模型验证按 1,000 条全量记录聚合。
- 检查点为 checkpoints/progress.tar 和 best.tar，按验证损失选择最佳。将 runtime.resume_path 指向已有实验目录可按完整轮次续训。冻结入口、静态依赖和配置由代码自动保存。定位训练不调用面向语音波形的 PESQ 或 SI-SDR 评测。

### SpatialNet-CORE

以 Hard_3D_ArrayA/SpatialNet_CORE_Lw_2026-11-16-04h32m15s 的 config.yaml 和 codes/models/dse/SpatialNet_CORE_v4.py 为准。当前 [SpatialNet_CORE_Lw.py](../dse/SpatialNet_CORE_Lw.py) 已把两个分支、球谐、标准折叠 TF-GCA、LGM、T-GConv 等选项固定到该实验所用形式。显式关闭新增的 use_input_normalization。6 通道可严格加载原 epoch 245 参数。对 8 通道，以相同种子初始化当前模型与改为 8 通道的原模型，397 项状态、实样本输出、损失与梯度逐值相同。

保留原实验的有符号俯仰、七阶球谐、6 层 SpatialNet、混合损失、Adam、学习率上限 0.001、10% 预热、余弦衰减至 0.000001、梯度裁剪 3 和随机种子 10。全局批量 8、每卡微批量 2、验证批量 4，默认 4 卡。每轮从 100,000 条抽 10,000 条，1,250 次更新，250 轮。训练结束保留项目自动评测。替换阵列会将输入麦克风和相邻闭环 IPD 对从 6 改为 8，并改变直接依赖通道数的参数维度。

## 后续联合实验的接口

定位坐标的方位从 +X 朝 +Y，SimMC 的方位从 +Y 朝 +X。硬解码后使用 to_array_doa 转为 (90° − 定位方位) mod 360°。soft_query 已按提取器的方位定义返回角度，勿重复转换。oracle_track 依赖已知位置和人数选槽，不能据此评估自主选人。端到端评测应另行注明目标身份来源、漏检、重复输出和无声处理。

共面阵列定位折叠上下半球，原提取配置保留俯仰正负。至少比较原始有符号真值、同样折叠的真值和实际定位查询。交叉组合更新前后的两个模型，分开报告定位变化、后端适应和交互。直接输入球谐或内部特征时还需独立适配提取器的条件接口，两份独立训练入口都没有开启联合训练。

## 来源与验证

- g8 的 Array_SE/Joint_Task/v1/exp/20261214_190013/codes 包含 ipd_model.py、ipd_loss.py 和 cascade.py。独立预训练来自 Location/IPDNet2_2D/exp/20261212_0109。
- Array_SE/Joint_Task_v2/v2_2/exp/20261216_222123/codes 提供两种球谐头和 SHLoss。复用项目球谐编码器，免去重复实现。
- 原网络基于 [Audio-WestlakeU/FN-SSL 的 IPDnet2](https://github.com/Audio-WestlakeU/FN-SSL/tree/main/IPDnet2)。上游出处保留在模型头部。
- 在项目根目录执行 `python -B -m unittest discover -s tests -p test_localization.py -v`，无需 GPU 即可核验坐标、五槽匹配、空槽、解码和学习率。
