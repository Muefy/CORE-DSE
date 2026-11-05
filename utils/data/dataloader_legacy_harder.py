"""直接读取旧 Harder v1、v2及v2 dry的 noisy/clean 文件和原始三维 CSV。"""

import sys
from pathlib import Path

# 直接运行当前文件时仍可定位项目中的公共读取模块。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data.dataloader_legacy_extraction import LegacyExtractionDataset, preview_dataset


class LegacyHarderDataset(LegacyExtractionDataset):
    """旧 Harder v1使用6通道、v2使用8通道，原参考类型及电平均不改变。"""

    DATASET_NAME = "Harder"
    DOA_DIMENSION = 3
    DOA_COLUMN = "target_doa_sph_deg"
    CSV_COLUMNS = (
        "filename", "num_speakers", "target_speaker_id", "target_doa_sph_deg",
        "target_distance_m", "interferer_speaker_ids", "interferer_doa_sph_deg",
        "interferer_distance_m", "interferer_sir_db", "noise_type", "noise_doa_sph_deg",
        "noise_distance_m", "noise_snr_db", "room_shape", "room_type", "room_dim_x_m",
        "room_dim_y_m", "room_dim_z_m", "rt60_s", "rir_mode", "rir_max_order",
        "rir_length_samples", "level_mode", "target_source_rms_dbfs", "target_extra_atten_db",
        "target_received_rms_dbfs", "sensor_noise_rms_dbfs_pre_clip", "final_scale",
    )


args = {
    "data_path": "/data/hdd0/wentao.hua/DataSets/Joint_Task_Harder_v1/train/noisy",  # 旧v1混合目录，v2可改为对应路径
    "csv_path": "/data/hdd0/wentao.hua/DataSets/Joint_Task_Harder_v1/train/train.csv",  # 原始CSV，无需改列名或转换
    "clean_path": None,  # None使用noisy同级clean，也可指定其他参考目录
    "sample_rate": 16000,  # 旧音频采样率
    "num_channels": 6,  # v1为6，v2及v2 dry必须改为8，不自动截断通道
    "length_in_seconds": 4.0,  # 同步截取的片段秒数
    "random_start_point": False,  # 是否随机裁剪，验证和检查默认固定起点
    "train": False,  # 本入口仅预览；训练时可在构造参数中设为True
    "seed": 10,  # 裁剪使用的根种子
    "num_data_tot": 1,  # 本次预览条数，正式读取可设None或需要的条数
    "reference_channel": 0,  # clean多通道时选择的目标通道
}


def main():
    """读取 args 指定的旧 Harder 数据并显示首条样本形状、人数和方向。"""
    return preview_dataset(LegacyHarderDataset, args)


if __name__ == "__main__":
    main()
