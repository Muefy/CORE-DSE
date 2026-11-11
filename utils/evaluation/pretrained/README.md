# 共享评估权重

两个开发分支均在 `utils/evaluation/pretrained/` 跟踪下列权重。实验快照从训练原项目读取共享权重，不复制这些二进制文件。推理配置记录共享目录，评估模块只读取本地文件；运行时不下载模型，也不读取用户缓存目录。

| 文件 | 来源 | SHA256 |
|---|---|---|
| `dnsmos/sig_bak_ovr.onnx` | 从现有 SEtrain/DNSMOS 定向复制，Microsoft DNS-Challenge DNSMOS 主模型 | `269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd` |
| `dnsmos/model_v8.onnx` | 从现有 SEtrain/DNSMOS 定向复制，Microsoft DNS-Challenge P.808 模型 | `9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91` |
| `nisqa/nisqa.tar` | 官方 NISQA v2.0 多维质量模型 | `7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c` |

DNSMOS 官方来源为 [Microsoft DNS-Challenge/DNSMOS](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS)，遵循该项目的 [MIT License](https://github.com/microsoft/DNS-Challenge/blob/master/LICENSE)。本地计算实现保留 ESPnet 202509 的 ONNX 计算定义；ESPnet 代码采用 [Apache-2.0](https://github.com/espnet/espnet/blob/master/LICENSE)。

NISQA 权重准备来源为 [官方 nisqa.tar](https://raw.githubusercontent.com/gabrielmittag/NISQA/master/weights/nisqa.tar)。权重采用 [CC BY-NC-SA 4.0](https://github.com/gabrielmittag/NISQA/blob/master/weights/LICENSE_model_weights)，NISQA 模型代码采用 [MIT License](https://github.com/gabrielmittag/NISQA/blob/master/LICENSE)。本地模型与特征计算摘自 TorchMetrics 1.8.2，保留其 Apache-2.0 及原 NISQA MIT 许可说明。

若原项目迁移到新路径，应显式调整推理配置的共享资源目录。缺失权重时评估启动报错，不会自动联网获取。
