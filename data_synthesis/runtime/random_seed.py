"""按数据划分、样本和处理阶段派生独立随机流，保持来源与合成配置解耦。"""

import hashlib
import json

import numpy as np


RANDOM_RULE_VERSION = 2


def stage_seed(seed, split, index, stage, speaker_index=0, retry=0):
    """为一个处理阶段生成稳定的 uint32 种子，不依赖方案、人数或片段时长。"""
    values = {"seed": seed, "index": index, "speaker_index": speaker_index, "retry": retry}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
            raise ValueError(f"{name} 必须为非负整数，当前为 {value!r}")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split 必须是非空字符串")
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage 必须是非空字符串")
    # 固定字段及版本标识避免 Python hash、进程号和配置顺序影响种子。
    payload = [RANDOM_RULE_VERSION, int(seed), split, int(index), stage, int(speaker_index), int(retry)]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "little")


def make_rng(seed, split, index, stage, speaker_index=0, retry=0):
    """构造只属于指定阶段的 RandomState，避免其他阶段消耗其随机数。"""
    return np.random.RandomState(stage_seed(seed, split, index, stage, speaker_index, retry))
