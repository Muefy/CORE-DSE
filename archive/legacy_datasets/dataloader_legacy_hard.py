"""直接读取旧 Joint_Task_Hard 的 noisy/clean 文件、场景人数及三维方向 CSV。"""

import sys
from pathlib import Path

# 直接运行当前文件时仍可定位项目中的公共读取模块。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data.dataloader_legacy_extraction import LegacyExtractionDataset, preview_dataset


class LegacyHardDataset(LegacyExtractionDataset):
    """旧 Hard 从 num_speakers 读取场景人数，监督仍为唯一目标 clean。"""

    DATASET_NAME = "Hard"
    DOA_DIMENSION = 3
    DOA_COLUMN = "target_doa_sph_deg"
    CSV_COLUMNS = (
        "filename", "num_speakers", "target_speaker_id", "target_doa_sph_deg",
        "target_distance_m", "interferer_speaker_ids", "interferer_doa_sph_deg",
        "interferer_distance_m", "interferer_sir_db", "noise_type", "noise_doa_sph_deg",
        "noise_distance_m", "noise_snr_db", "room_shape", "room_dim_x_m",
        "room_dim_y_m", "room_dim_z_m", "rt60_s",
    )


args = {
    "data_path": "/data/hdd0/wentao.hua/DataSets/Joint_Task_Hard/train/noisy",  # 旧六通道混合目录
    "csv_path": "/data/hdd0/wentao.hua/DataSets/Joint_Task_Hard/train/train.csv",  # 原始训练CSV
    "clean_path": None,  # None使用noisy同级clean，也可指定其他参考目录
    "sample_rate": 16000,  # 旧音频采样率
    "num_channels": 6,  # 混合通道数，不自动截断或补齐
    "length_in_seconds": 4.0,  # 同步截取的片段秒数
    "random_start_point": False,  # 是否随机裁剪，验证和检查默认固定起点
    "train": False,  # 本入口仅预览；训练时可在构造参数中设为True
    "seed": 10,  # 裁剪使用的根种子
    "num_data_tot": 1,  # 本次预览条数，正式读取可设None或需要的条数
    "reference_channel": 0,  # clean多通道时选择的目标通道
}


def main():
    """读取 args 指定的旧 Hard 数据并显示首条样本形状、人数和方向。"""
    return preview_dataset(LegacyHardDataset, args)


if __name__ == "__main__":
    main()
