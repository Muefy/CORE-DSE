# 功能：对三维目标方向数据执行 CORE-DSE 推理与评估。
# 本次修改：模型导入路径更新为 models.SpatialNet_CORE.CORE。
import os
import shutil
import ast
import math
import torch
import argparse
import soundfile as sf
import pandas as pd
from tqdm import tqdm
from omegaconf import OmegaConf
import datetime

from models.SpatialNet_CORE import CORE as Model

def parse_spherical_doa(value):
    """将 CSV 中的 "(方位角,俯仰角)" 解析为两个浮点数。"""
    try:
        doa = ast.literal_eval(value) if isinstance(value, str) else value
        azimuth, elevation = doa
        azimuth = float(azimuth)
        elevation = float(elevation)
    except (TypeError, ValueError, SyntaxError) as exc:
        raise ValueError(f"无效的 target_doa_sph_deg: {value!r}") from exc

    if not math.isfinite(azimuth) or not math.isfinite(elevation):
        raise ValueError(f"target_doa_sph_deg 包含非有限值: {value!r}")
    if not -90.0 <= elevation <= 90.0:
        raise ValueError(f"目标俯仰角必须位于 [-90, 90] 度: {value!r}")

    return azimuth % 360.0, elevation


def main(args):
    # 加载配置文件
    cfg = OmegaConf.load(args.config)

    # ==========================================
    # 1. 测试集路径
    # ==========================================
    test_dirs = [
        "E:/Programs/Python/Speech_Enhancement/Datasets/LibriSpeech/data_test_260607_harder_v1",
    ]

    # 设置设备
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 2. 加载模型
    # ==========================================
    train_cfg_path = cfg.network.config

    if os.path.exists(train_cfg_path):
        # 读取训练时的配置文件
        train_cfg = OmegaConf.load(train_cfg_path)

        # 检查训练配置中是否存在 network_config 字段
        if "network_config" in train_cfg:
            # 使用训练时的参数初始化模型
            model = Model(**train_cfg.network_config).to(device)
        else:
            # 如果训练配置里没写，则使用默认参数
            model = Model().to(device)
    else:
        # 如果找不到训练配置文件，回退到默认初始化
        model = Model().to(device)

    ckpt_path = cfg.network.checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"✅ Model loaded from {ckpt_path}")

    # 获取实验路径信息
    exp_path = cfg.network.exp_path
    ckpt_name = cfg.Data.ckpt_name

    # 定义所有结果的父目录
    enh_base_dir = os.path.join(exp_path, f"{ckpt_name}_enhanced")
    os.makedirs(enh_base_dir, exist_ok=True)

    # ==========================================
    # [NEW] 初始化总结果汇总文件
    # ==========================================
    summary_file_path = os.path.join(enh_base_dir, "evaluation_summary.txt")

    # 使用 "a" (append) 模式打开。如果文件不存在会自动创建。
    with open(summary_file_path, "a", encoding="utf-8") as f:
        # 写入一个显著的分隔符，标记这是一次新的脚本运行
        f.write("\n" + "#" * 80 + "\n")
        f.write(f" Model: {ckpt_name}\n")
        f.write(f" Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("#" * 80 + "\n\n")

    # ==========================================
    # 3. 遍历数据集进行推理 + 评估 + 汇总
    # ==========================================
    for data_root in test_dirs:
        dataset_name = os.path.basename(data_root)
        print(f"\n🚀 Processing dataset: {dataset_name}")

        # 定义输入目录
        noisy_folder = os.path.join(data_root, "noisy")
        clean_folder = os.path.join(data_root, "clean")

        if not os.path.exists(noisy_folder):
            print(f"⚠️  Directory not found: {noisy_folder}, skipping...")
            continue

        # 定义当前数据集的输出目录
        enh_folder = os.path.join(enh_base_dir, dataset_name)
        os.makedirs(enh_folder, exist_ok=True)

        # 获取音频列表
        noisy_wavs = sorted(
            list(filter(lambda x: x.endswith("wav"), os.listdir(noisy_folder)))
        )

        # ==========================================
        # 读取当前测试集的 CSV 标注文件，使用 filename 精确匹配
        # ==========================================
        csv_path = os.path.join(data_root, "test.csv")
        doa_dict = {}
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            for fname, doa in zip(df["filename"], df["target_doa_sph_deg"]):
                doa_dict[str(fname)] = doa
        else:
            print(f"⚠️ Warning: 找不到标注文件 {csv_path}，默认使用 (0, 0) 度。")

        inf_scp_list = []
        ref_scp_list = []
        noisy_scp_list = []

        # --- A. 推理阶段 (Inference) ---
        print(f"Inferring...")
        for wav_name in tqdm(noisy_wavs):
            # 路径处理与 UID 提取
            uid = wav_name.split("_noisy.wav")[0]
            if uid == wav_name:
                uid = os.path.splitext(wav_name)[0]

            # 读取音频
            noisy_path = os.path.join(noisy_folder, wav_name)
            noisy, fs = sf.read(noisy_path, dtype="float32")
            if len(noisy.shape) > 1:
                noisy = noisy.T

            # ==========================================
            # 根据 filename 精确读取目标 DOA
            # ==========================================
            doa_spherical = doa_dict.get(wav_name)

            if doa_spherical is None:
                doa_spherical = (0.0, 0.0)

            # 解析球坐标 DOA，转为 [B, 2] 的 [方位角, 俯仰角] Tensor
            target_azimuth, target_elevation = parse_spherical_doa(doa_spherical)
            target_dir_tensor = torch.tensor(
                [[target_azimuth, target_elevation]],
                dtype=torch.float32,
                device=device,
            )

            # 推理
            input_tensor = torch.FloatTensor(noisy).unsqueeze(0).to(device)
            with torch.inference_mode():
                output = model(input_tensor, target_dir_tensor)
            enhanced = output.cpu().detach().numpy().squeeze()

            # 保存路径处理
            enh_filename = f"{uid}_enhanced.wav"
            enh_path = os.path.join(enh_folder, enh_filename)

            ref_path = os.path.join(clean_folder, wav_name)

            # 保存音频
            sf.write(enh_path, enhanced, fs)

            # 记录 SCP
            inf_scp_list.append([uid, enh_path])
            ref_scp_list.append([uid, ref_path])
            noisy_scp_list.append([uid, noisy_path])

        # 保存 SCP 文件
        with open(os.path.join(enh_folder, "enhanced.scp"), "w") as f:
            for uid, path in inf_scp_list:
                f.write(f"{uid} {path}\n")
        with open(os.path.join(enh_folder, "clean.scp"), "w") as f:
            for uid, path in ref_scp_list:
                f.write(f"{uid} {path}\n")
        with open(os.path.join(enh_folder, "noisy.scp"), "w") as f:
            for uid, path in noisy_scp_list:
                f.write(f"{uid} {path}\n")

        # --- B. 评估阶段 (Evaluation) ---
        print(f"Evaluating...")
        # 定义评估结果输出目录
        eval_output_dir = os.path.join(enh_folder, "scoring_intrusive_enhanced")
        dnsmos_output_dir = os.path.join(enh_folder, "scoring_dnsmos_enhanced")

        eval_cmd = (
            "python ./utils/evaluation/calculate_intrusive_torchmetrics.py "
            f"--ref_scp {enh_folder}/clean.scp "
            f"--inf_scp {enh_folder}/enhanced.scp "
            f"--noisy_scp {enh_folder}/noisy.scp "
            f"--output_dir {eval_output_dir} "
            "--nj 8 "
            "--chunksize 1000"
        )

        dnsmos_cmd = (
            "python ./utils/evaluation/calculate_dnsmos.py "
            f"--inf_scp {enh_folder}/enhanced.scp "
            f"--output_dir {dnsmos_output_dir} "
            f"--device {device}"
        )

        exit_code = os.system(eval_cmd)
        dnsmos_exit_code = os.system(dnsmos_cmd)

        # --- C. 结果汇总阶段 (Summary) ---
        # 始终使用 "a" 模式追加内容
        result_txt_path = os.path.join(eval_output_dir, "RESULTS.txt")
        dnsmos_result_txt_path = os.path.join(dnsmos_output_dir, "RESULTS.txt")
        evaluation_results = (
            ("Intrusive", exit_code, result_txt_path),
            ("DNSMOS", dnsmos_exit_code, dnsmos_result_txt_path),
        )

        with open(summary_file_path, "a", encoding="utf-8") as summary_f:
            summary_f.write(f"Dataset: {dataset_name}\n")
            summary_f.write("-" * 40 + "\n")

            for result_index, (eval_name, result_exit_code, result_path) in enumerate(
                evaluation_results
            ):
                if result_exit_code == 0 and os.path.exists(result_path):
                    try:
                        with open(result_path, "r", encoding="utf-8") as res_f:
                            content = res_f.read().strip()
                            summary_f.write(content + "\n")
                        print(
                            f"📑 {eval_name} results appended to summary for {dataset_name}"
                        )
                    except Exception as e:
                        error_msg = f"Error reading {eval_name} results: {str(e)}"
                        print(f"❌ {error_msg}")
                        summary_f.write(f"{error_msg}\n")
                else:
                    fail_msg = (
                        f"{eval_name} evaluation failed or RESULTS.txt not found."
                    )
                    print(f"⚠️ {fail_msg}")
                    summary_f.write(f"{fail_msg}\n")
                if result_index < len(evaluation_results) - 1:
                    summary_f.write("\n")

            summary_f.write("\n" + "=" * 60 + "\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-C",
        "--config",
        default="configs/cfg_infer.yaml",
        help="config file path",
    )
    parser.add_argument("-D", "--device", default="0", help="GPU index")
    args = parser.parse_args()

    main(args)
