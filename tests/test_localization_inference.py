"""用已知方向和无标注混音验证定位推理、输出身份检查及免前向复评。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from utils.evaluation.localization_evaluation import evaluate_localization
from utils.inference.inference_data import build_samples, file_sha256, input_identity, read_sample
from utils.inference.inference_output import inspect_output_states, write_json
from utils.inference.localization_decoder import build_localization_decoder
from utils.training.automatic_evaluation import _validate_localization_outputs
from utils.inference.localization_output import localize_sample, publish_localization, read_localization_predictions


class _KnownDirection(torch.nn.Module):
    """用固定模板模拟一个声源和一个空槽，检查推理是否保持通道顺序与音频原长。"""

    def __init__(self, feature):
        """接收已知方向的球谐系数。"""
        super().__init__()
        self.projection = torch.nn.Identity()
        self.head, self.max_sources = "sh_direct", 2
        self.n_fft, self.hop_length, self.time_pool, self.sample_rate = 512, 256, 5, 16000
        self.feature = feature

    def forward(self, mixture):
        """每帧返回同一个已知方向与空槽，不读取任何标签。"""
        if mixture.shape != (1, 2689, 2):
            raise ValueError(f"推理输入不符合预期：{mixture.shape}")
        output = torch.stack((self.feature, torch.zeros_like(self.feature)))
        return self.projection(output[None, None].expand(1, 2, 2, -1))


class LocalizationInferenceTest(unittest.TestCase):
    """覆盖无参考推理、方向时标、复评校验和分组统计。"""

    def test_automatic_identity(self):
        """同名测试集的混音变化须重推，只有标注更新时只需重新评分。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "test.csv"
            path.write_text("sample_id,mixture_path\n001,mix.wav\n", encoding="utf-8")
            sf.write(root / "mix.wav", np.ones((2048, 2)) * .2, 16000)
            dataset = {"name": "room", "csv_path": str(path), "sample_rate": 16000, "num_channels": 2}
            config = {"datasets": [dataset], "decoder": {"elevation_range_deg": [0, 90]}, "metrics": {},
                      "runtime": {"seed": 10, "deterministic": False}}
            samples = build_samples(dataset, "localization_3d")
            previous = {"input_identity": input_identity(dataset, samples, "localization_3d"),
                        "prediction_definition": {"runtime": dict(config["runtime"])},
                        "metric_metadata": {"csv_sha256": file_sha256(path), "scene_metadata": None,
                                            "decoder": dict(config["decoder"]), "metrics": {}}}
            info = {"inference": {"config": "configs/cfg_infer_ssl.yaml"}}

            def inspect():
                """模拟在不加载模型的情况下检查已发布结果。"""
                states = {"all_inferred": True, "all_evaluated": True, "datasets": {"room": {"model": previous}}}
                with patch("utils.inference.inference_config.load_inference_config", return_value=(config, {}, {})):
                    _validate_localization_outputs(root, info, states)
                return states["all_inferred"], states["all_evaluated"]

            self.assertEqual(inspect(), (True, True))
            previous["fixed_elevation_range_deg"] = [0, 60]
            self.assertEqual(inspect(), (False, False))
            previous["fixed_elevation_range_deg"] = None
            previous["metric_metadata"]["decoder"]["elevation_range_deg"] = [0, 60]
            self.assertEqual(inspect(), (True, False))
            previous["metric_metadata"]["decoder"] = dict(config["decoder"])
            previous["prediction_definition"]["runtime"]["seed"] = 0
            self.assertEqual(inspect(), (False, False))
            previous["prediction_definition"]["runtime"]["seed"] = 10
            path.write_text("sample_id,mixture_path,num_speakers\n001,mix.wav,1\n", encoding="utf-8")
            self.assertEqual(inspect(), (True, False))
            sf.write(root / "mix.wav", np.ones((2048, 2)) * .4, 16000)
            self.assertEqual(inspect(), (False, False))

    def test_inference_and_rescore(self):
        """混音推理后再补负俯仰标注，通过保存的预测重算门限和方向网格。"""
        with TemporaryDirectory() as directory:
            root = Path(directory) / "room"
            root.mkdir()
            path = root / "test.csv"
            path.write_text("sample_id,mixture_path\n001,mix.wav\n", encoding="utf-8")
            sf.write(root / "mix.wav", np.ones((2689, 2)) * .2, 16000)
            dataset = {"name": "room", "csv_path": str(path), "sample_rate": 16000, "num_channels": 2}
            samples = build_samples(dataset, "localization_3d")
            self.assertNotIn("speaker_doas_deg", samples[0])
            wave, _ = read_sample(samples[0], dataset, load_targets=False)
            train = {"network_config": {"head": "sh_direct", "max_sources": 2},
                     "decoder": {"presence_mse": .4, "elevation_range_deg": [0, 5]}}
            decoder = build_localization_decoder(train)
            model = _KnownDirection(decoder.encode(torch.tensor([[90., 4.]]))[0])
            output = {"save_raw_predictions": True, "save_spatial_features": True}
            staged, folder = root / "staging", root / "model_output"
            with self.assertRaisesRegex(ValueError, "录音过短"):
                localize_sample(model, decoder, wave[:, :1023], samples[0], "cpu", staged, "1", output)
            row = localize_sample(model, decoder, wave, samples[0], "cpu", staged, "1", output)
            indexed = publish_localization(staged, folder, [row], samples)
            prediction = folder / row["prediction_path"]
            with np.load(prediction, allow_pickle=False) as data:
                np.testing.assert_allclose(data["frame_time_s"], [.032, .112])
                np.testing.assert_array_equal(data["detected"], [[True, False], [True, False]])
                np.testing.assert_array_equal(data["azimuth_deg"][:, 0], [0., 0.])
                self.assertEqual(data["spatial_features"].shape, (2, 2, 128))
                self.assertEqual(data["raw_predictions"].shape, (2, 2, 128))

            config = {"decoder": train["decoder"], "metrics": {"tolerances_deg": [1, 5]}}
            with self.assertRaisesRegex(ValueError, "speaker_doas_deg"):
                evaluate_localization(root, dataset, samples, indexed, config, train, lambda: None)
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id", "mixture_path", "speaker_doas_deg", "num_speakers", "target_index"])
                writer.writerow(["001", "mix.wav", "[[0, -4]]", 1, 0])
            for bounds in ([0, 5], [0, 6]):
                config["decoder"] = dict(train["decoder"], elevation_range_deg=bounds)
                metadata = evaluate_localization(root, dataset, samples, indexed, config, train, lambda: None)
                report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(report["overall"]["f1_5deg"], 1.)
                self.assertEqual(report["groups"]["num_speakers"]["1"]["valid_frames"], 2)
                self.assertIn("[-30, 0)", report["groups"]["target_elevation_deg"])
            state = {"inference_status": "completed", "evaluation_status": "completed",
                     "prediction_naming": "localization_npz", "metric_metadata": metadata,
                     "manifest_sha256": file_sha256(folder / "outputs.csv"),
                     "input_identity": input_identity(dataset, samples, "localization_3d")}
            write_json(root / "run.json", {"outputs": {"model": state}})
            self.assertTrue(inspect_output_states(directory)["all_evaluated"])
            (root / "summary.csv").write_bytes(b"damaged")
            status = inspect_output_states(directory)
            self.assertTrue(status["all_inferred"])
            self.assertFalse(status["all_evaluated"])
            prediction.write_bytes(b"corrupted")
            self.assertFalse(inspect_output_states(directory)["all_inferred"])
            with self.assertRaisesRegex(ValueError, "校验值"):
                read_localization_predictions(folder / "outputs.csv", samples)
