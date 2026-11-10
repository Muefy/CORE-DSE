"""生成三维 Harder 场景数据，按房型配置选择声学渲染方式。

实际生成由 codes 中的冻结快照子进程执行。
默认保存干声和早期混响两套目标，主 CSV 使用早期混响目标。
修改顶部 args 后可直接在 VS Code 运行；只生成测试集时将 splits 改为 ["test"]。
来源、场景和整体电平使用独立随机流，原始语料保持不变。
"""

import sys
from pathlib import Path

# 从任何工作目录直接运行入口时，均从所属项目加载本地模块。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_synthesis.runtime.synthesis_args import validate_args
from data_synthesis.runtime.synthesis_runner import run_generation, run_prepared
from data_synthesis.output.synthesis_snapshot import verify_entry_snapshot
from data_synthesis.scene.scene_harder import sample_scene


args = {
    "librispeech_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech",  # LibriSpeech 总根目录，三个方案共用来源
    "train_csvs": ["/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/train-clean-100.csv", "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/train-clean-360.csv"],  # 训练语音索引，可填写多份 CSV
    "valid_csv": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/dev-clean.csv",  # 验证语音索引
    "test_csv": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/test-clean.csv",  # 测试语音索引，only-test 也使用此文件
    "noise_root": "/data/ssd1/wentao.hua/DataSet/DNS3_Noise",  # 完整噪声库，固定划分三个互斥来源池

    "save_root": "/data/ssd1/wentao.hua/DataSet/CORE_DSE_Synthesis/Harder",  # 本次数据集的新目录，已存在时拒绝覆盖
    "splits": ["train", "valid", "test"],  # 本次生成划分，仅测试时填 ["test"]
    "sample_counts": {"train": 100000, "valid": 1000, "test": 1000},  # 各划分混合条数，增大数量只追加固定编号

    "sample_rate": 16000,  # 输入及输出采样率，不做隐式重采样
    "duration": 10.0,  # 片段秒数，共有时长范围保持原始内容前缀
    "seed": 0,  # 唯一根种子，来源随机流不依赖合成方案
    "num_workers": 32,  # 并行生成进程数
    "threads_per_worker": 1,  # 每个生成进程的计算线程数

    "array_id": "B",  # A 六麦圆阵、B 八麦矩形阵或 custom
    "microphone_positions_m": None,  # 自定义阵列相对坐标，格式为每麦克风 [x,y,z]
    "speaker_count": [1, 5],  # 固定人数填整数，随机人数填闭区间 [最少,最多]
    "speaker_probabilities": [0.05, 0.25, 0.25, 0.25, 0.20],  # 随机人数概率；None 表示区间内均匀

    "target_type": "both",  # dry 对齐干声、early_reb 早期混响，both 保存两套
    "early_ms": 50.0,  # 逐源早期混响窗口，单位毫秒
    "significant_threshold": 1e-4,  # 识别 RIR 首个有效到达点的相对阈值

    "noise_split_ratios": [0.8, 0.1, 0.1],  # 完整噪声库的 train、valid、test 固定比例
    "snr_db": [-15.0, 5.0],  # 目标 Mic0 完整声像相对噪声的 SNR，可填固定值或区间
    "sir_db": [-10.0, 10.0],  # 目标相对每名干扰的 SIR，可填固定值或区间
    "rms_dbfs": [-35.0, -15.0],  # 训练混合 Mic0 整体 RMS，峰值保护前随机目标电平
    "peak_limit": 0.9,  # 全部混合通道及全部参考共同保护的峰值上限
    "wav_subtype": "PCM_16",  # WAV 编码：PCM_16、PCM_24、PCM_32、FLOAT 或 DOUBLE

    "room_profiles": {  # 小、中、大房间的完整预设
        "small": {  # 小房间
            "probability": 1.0 / 3.0,  # 小房间采样概率
            "dimensions": [[3.0, 6.0], [3.0, 5.0], [2.4, 3.5]],  # 长宽高区间
            "rt60": [0.10, 0.35],  # 小房间 RT60 区间
            "rir_mode": "ism",  # 镜像源法
        },
        "medium": {  # 中房间
            "probability": 1.0 / 3.0,  # 中房间采样概率
            "dimensions": [[5.0, 10.0], [4.0, 8.0], [2.5, 4.0]],  # 长宽高区间
            "rt60": [0.25, 0.65],  # 中房间 RT60 区间
            "rir_mode": "ism",  # 镜像源法
        },
        "large": {  # 大房间
            "probability": 1.0 / 3.0,  # 大房间采样概率
            "dimensions": [[8.0, 15.0], [6.0, 10.0], [3.0, 6.0]],  # 长宽高区间
            "rt60": [0.45, 1.00],  # 大房间 RT60 区间
            "rir_mode": "hybrid",  # 镜像源法与射线追踪
        },
    },

    "min_wall_distance": 0.5,  # 声源及所有麦克风距墙的最小距离
    "speaker_distance": [0.5, 5.0],  # 说话人相对阵列参考原点的距离区间，单位米
    "noise_distance": [0.5, 5.0],  # 点噪声相对阵列参考原点的距离区间，单位米
    "array_height": [0.8, 2.0],  # 阵列中心高度区间，单位米
    "min_speaker_angle_deg": 5.0,  # 语音源之间的最小夹角，单位度
    "elevation_deg": [-90.0, 90.0],  # 球面方向采样的俯仰角范围
    "diffuse_probability": 0.1,  # 使用扩散噪声的概率，其余使用点噪声

    "sound_speed": 343.0,  # 声速，单位米每秒
    "hybrid_max_order": 3,  # 大房间混合声学渲染的镜像法最高阶数
    "scene_max_trials": 25,  # 一次场景采样内部的最大重试次数
    "direction_max_trials": 2000,  # 逐声源方向采样的最大尝试次数
    "sample_max_retries": 10,  # 每条样本仅重试声学场景的次数，不重抽来源

    "split_overrides": {  # 只覆盖本划分的合成参数，来源身份项保持公共
        "valid": {"rms_dbfs": -25.0},  # 验证集峰值保护前的 Mic0 目标 RMS
        "test": {"rms_dbfs": -25.0},  # 测试集独立参数；可在此追加人数、阵列等覆盖
    },
}


def main(run_args=None):
    """校验参数后启动冻结代码，由冻结入口准备语料并生成数据。"""
    entry_path = str(Path(__file__).resolve())
    verify_entry_snapshot(entry_path)
    prepared_result = run_prepared(entry_path, sample_scene, scenario="harder")
    if prepared_result is not None:
        return prepared_result
    config = validate_args(args if run_args is None else run_args, "harder")
    return run_generation(config, entry_path=entry_path)


if __name__ == "__main__":
    main()
