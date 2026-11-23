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
    """返回零基槽位目录中采用一基路号的参考路径。"""
    return Path("reference", target_type, f"speaker_{speaker_index:02d}",
                f"{sample_id}_ref_{speaker_index + 1:02d}.wav")


def estimate_filename(sample_id, speaker_index):
    """按零基参考或模型槽位生成一基编号的 FLAC 估计音频文件名。"""
    return f"{sample_id}_est_{speaker_index + 1:02d}.flac"
