"""区分可重选的音频内容与必须立即报错的来源完整性问题。"""

import io

import numpy as np
import soundfile as sf


class UnusableAudioError(ValueError):
    """当前合法候选为静音或量化后无有效能量，可在同素材池内重选。"""


def require_audio_energy(audio, description, *, wav_subtype=None):
    """校验真实能量，可额外验证目标编码；不修改幅度或添加稳定常数。"""
    values = np.asarray(audio)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{description} 为空或包含 NaN、无穷大")
    if not np.any(values != 0.0):
        raise UnusableAudioError(f"{description} 的实际片段全静音")
    if wav_subtype is not None:
        with io.BytesIO() as buffer:
            sf.write(buffer, values, 16000, subtype=wav_subtype, format="WAV")
            buffer.seek(0)
            decoded, _ = sf.read(buffer, dtype="float32", always_2d=True)
        if not np.any(decoded[:, 0] != 0.0):
            raise UnusableAudioError(f"{description} 经 {wav_subtype} 编码后全静音")
