"""读取模型和混合音频的评估报告，并绘制不同测试条件下的指标曲线。"""

from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.visualization.metric_sweeps import plot_metric_sweeps


args = {
    "output_dir": None,  # 图表输出根目录，按扫参组分别存放 PNG。
    "series": [  # 曲线来源，kind 可选 summary、matched_speaker、mixture。
        # {"label": "Model A", "kind": "summary", "root": "/path/to/model_outputs"},
        # {"label": "Model B", "kind": "matched_speaker", "root": "/path/to/model_outputs",
        #  "speaker_index": 0, "missing_datasets": ["test_condition_2"]},
        # {"label": "Mixture (Mic 0)", "kind": "mixture", "root": "/path/to/datasets",
        #  "reference_type": "early_reb", "speaker_scope": "speaker_0"},
        # 模型曲线可设 output_name（默认 model），各曲线可设 color、marker、linestyle。
    ],
    "sweeps": [  # 横轴取值及测试集目录名按显示顺序填写。
        # {"name": "snr", "label": "SNR", "x_label": "SNR (dB)",
        #  "points": [(-5, "test_condition_1"), (0, "test_condition_2")],
        #  "metrics": ["pesq", "estoi", "si_sdr", "wer", "utmos"],
        #  "conditions": "固定的实验条件", "note": "图注"},
    ],
    "metrics": {},  # 添加或覆盖指标，格式为 {键: {metric: 报告名, label: 纵轴名, scale: 比例}}。
    "style": {
        "dpi": 300,  # PNG 分辨率。
        "figure_size_inches": (9.7, 5.65),  # 画布起始宽与高，单位为英寸。
        "annotate_points": True,  # 直接标注曲线数据点。
        "annotation_font_pt": 14,  # 数据标签字号。
    },
}


def main(options=None):
    """用当前参数或调用方传入的配置生成曲线图。"""
    return plot_metric_sweeps(args if options is None else options)


if __name__ == "__main__":
    for path in main():
        print(path)
