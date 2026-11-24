"""定义数据集和推理共用的样本编号及音频文件名。"""

from pathlib import Path


REFERENCE_TYPES = ("early_reb", "direct", "dry")


def sample_number(index, total):
    """用划分样本总数的位数格式化从 1 开始的编号。"""
    return f"{index:0{len(str(total))}d}"


def mixture_relative_path(sample_id):
    """返回混合音频相对于所在划分的路径。"""
    return Path("mixture", f"{sample_id}_mix.wav")


def reference_relative_path(sample_id, target_type, speaker_index):
    """按零基说话人编号生成参考音频的相对路径。"""
    return Path("reference", target_type, f"speaker_{speaker_index:02d}",
                f"{sample_id}_ref_{speaker_index:02d}.wav")


def matches_reference_path(path, sample_id, target_type, speaker_index, root=Path()):
    """校验清单中的参考路径，允许同一说话人槽位的历史一基文件名。"""
    expected = root / reference_relative_path(sample_id, target_type, speaker_index)
    return path == expected or path == expected.with_name(f"{sample_id}_ref_{speaker_index + 1:02d}.wav")


def estimate_filename(sample_id, speaker_index):
    """按零基参考或模型槽位生成 FLAC 估计音频文件名。"""
    return f"{sample_id}_est_{speaker_index:02d}.flac"
