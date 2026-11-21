# 共享评估权重

实验快照从训练原项目读取共享权重。推理配置记录共享目录，评估模块从该目录读取本地文件，运行时无需网络或用户缓存目录。

## DNSMOS 和 NISQA

两个开发分支均跟踪以下文件。

| 文件 | 来源 | SHA256 |
|---|---|---|
| `dnsmos/sig_bak_ovr.onnx` | 从现有 SEtrain/DNSMOS 定向复制，Microsoft DNS-Challenge DNSMOS 主模型 | `269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd` |
| `dnsmos/model_v8.onnx` | 从现有 SEtrain/DNSMOS 定向复制，Microsoft DNS-Challenge P.808 模型 | `9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91` |
| `nisqa/nisqa.tar` | 官方 NISQA v2.0 多维质量模型 | `7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c` |

DNSMOS 官方来源为 [Microsoft DNS-Challenge/DNSMOS](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS)，遵循该项目的 [MIT License](https://github.com/microsoft/DNS-Challenge/blob/master/LICENSE)。本地计算实现保留 ESPnet 202509 的 ONNX 计算定义；ESPnet 代码采用 [Apache-2.0](https://github.com/espnet/espnet/blob/master/LICENSE)。

NISQA 权重准备来源为 [官方 nisqa.tar](https://raw.githubusercontent.com/gabrielmittag/NISQA/master/weights/nisqa.tar)。权重采用 [CC BY-NC-SA 4.0](https://github.com/gabrielmittag/NISQA/blob/master/weights/LICENSE_model_weights)，NISQA 模型代码采用 [MIT License](https://github.com/gabrielmittag/NISQA/blob/master/LICENSE)。本地模型与特征计算摘自 TorchMetrics 1.8.2，保留其 Apache-2.0 及原 NISQA MIT 许可说明。

## SpkSim、WER 和 UTMOS

按下表的固定版本准备资源。`spksim/`、`wer/` 和 `utmos/` 由 Git 忽略。评估启动时检查文件完整性和 SHA256，并记录实际依赖及模型版本。

| 本地文件 | 固定来源 | SHA256 |
|---|---|---|
| `spksim/wavlm_large_finetune.pth` | [UniSpeech 权重镜像 f127f69](https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval/blob/f127f699a44abb1c6e05f03522bd1b8c48be3184/wavlm_large_finetune.pth) | `51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b` |
| `spksim/config.json` | [Microsoft WavLM-Large 架构配置 c1423ed](https://huggingface.co/microsoft/wavlm-large/blob/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c/config.json) | `a3d8fe831aaf63d725b54a8ac36f3549cd4365c5086774b2c89cabbc6f9e129d` |
| `wer/model.safetensors` | [OpenAI Whisper large-v3 06f233f](https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/model.safetensors) | `a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95` |
| `utmos/utmos22_strong_step7459_v1.pt` | [SpeechMOS 官方发布文件](https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt)，v1.2.0 加载同一权重 | `38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff` |

`wer/` 从 [同一 Whisper revision](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) 准备 `config.json`、`generation_config.json`、`preprocessor_config.json`、`tokenizer.json`、`tokenizer_config.json`、`normalizer.json`、`special_tokens_map.json`、`added_tokens.json`、`merges.txt` 和 `vocab.json`。各文件的校验值由 `speaker_text_metrics.py` 固定。此版权重及模型卡采用 [Apache-2.0](https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/README.md)。

SpkSim 使用 [Microsoft UniSpeech 的 WavLM Large 声纹验证检查点](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification)，选择 `Fix pre-train: No` 的版本。镜像文件按 [UniSpeech 的 CC BY-SA 3.0](https://github.com/microsoft/UniSpeech/blob/main/LICENSE) 提供。本地推理参考 [Open TTS Leaderboard 2e35df7 的权重键转换和声纹头](https://github.com/huggingface/open-tts-leaderboard/blob/2e35df74c115fe5d2a3b652acd2907820aeee8d5/transformers/score_similarity.py)，该项目采用 [Apache-2.0](https://github.com/huggingface/open-tts-leaderboard/blob/2e35df74c115fe5d2a3b652acd2907820aeee8d5/LICENSE)。本地版本独立读取已校验文件，以完整语音和独立注册录音计算嵌入余弦相似度。

UTMOS 的评分头及波形口径来自 [SpeechMOS v1.2.0](https://github.com/tarepan/SpeechMOS/tree/ed25eacbfa42b99156c36ebec67a733b5dbb9b79)。本地使用 TorchAudio 的 wav2vec2 base 主干，按 SpeechMOS 的对应参数加载并在整段特征上汇总分数。SpeechMOS 代码为 [MIT License](https://github.com/tarepan/SpeechMOS/blob/ed25eacbfa42b99156c36ebec67a733b5dbb9b79/LICENSE)，Copyright (c) 2023 tarepan。权重源自 [sarulab-speech/UTMOS22](https://github.com/sarulab-speech/UTMOS22)，Copyright (c) 2022 Saruwatari & Koyama laboratory, The University of Tokyo，采用 [MIT License](https://github.com/sarulab-speech/UTMOS22/blob/master/LICENSE)。

若原项目迁移到新路径，应显式调整推理配置的共享资源目录。缺失权重时评估启动报错，不会自动联网获取。

## 多 ASR 评估资源

新流程使用独立 `asr/` 目录，保留上述 `wer/` 给历史冻结代码。通过 `scripts/inference/prepare_asr_resources.py` 的 `models` 列表准备需要的模型；每个模型独立生成完整文件清单，运行时仅校验选中的模型。该目录由 Git 忽略，其他服务器应运行同一资源准备脚本。

| 选择名称 | 官方模型 | 固定 revision |
|---|---|---|
| `whisper` | [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` |
| `qwen` | [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | `5eb144179a02acc5e5ba31e748d22b0cf3e303b0` |

各目录 `manifest.json` 的固定 SHA256 以及公共英语规范化词表的哈希见 `utils/evaluation/asr_config.py`。只使用 Qwen 时也沿用同一规范化词表，无需加载 Whisper 权重。推理由独立 `Conda_AALab_asr` 环境执行，依赖版本见 `requirements-asr.txt`。
