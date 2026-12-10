"""核验实录混音受监督目标筛选、参考选择和原生入口的配置。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from data.output.audio_paths import reference_relative_path
from scripts.inference.evaluate_realmc import main
from utils.evaluation.mixture_evaluation import _prepare_samples


class RealMCMixtureTest(unittest.TestCase):
    """覆盖实录的局部参考、无参考混音和损坏参考。"""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        wave = np.full(64, 0.01, dtype="float32")
        paths = [reference_relative_path("partial", "early_reb", index) for index in range(2)]
        for path in paths:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(self.root / path, wave, 16000)
        self.first_reference = self.root / paths[0]
        sf.write(self.root / "partial.wav", np.stack([wave, wave], axis=1), 16000)
        fields = ("sample_id", "mixture_path", "target_paths", "speaker_doas_deg", "num_speakers", "target_index")
        with (self.root / "test.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerow(("partial", "partial.wav", json.dumps([str(path) for path in paths]),
                             "[[12,0],[35,0]]", 3, 0))
            writer.writerow(("no-early", "no-early.wav", "[]", "[[12,0]]", 3, 0))
        with (self.root / "annotations.jsonl").open("w", encoding="utf-8") as stream:
            stream.write(json.dumps({"sample_id": "partial", "target_paths_by_type": {
                "early_reb": [str(path) for path in paths], "direct": ["unavailable.wav"]}}) + "\n")
            stream.write(json.dumps({"sample_id": "no-early", "target_paths_by_type": {}}) + "\n")
        self.dataset = {
            "name": "RealMC", "csv_path": str(self.root / "test.csv"), "num_channels": 2,
            "sample_rate": 16000, "target_channel": 0, "dimension": 3, "target_count": None,
        }

    def test_only_early_and_does_not_open_an_unreferenced_mix(self):
        """早期声基线只读取当前两路目标，并保留现场三人信息。"""
        kinds, samples, skipped = _prepare_samples(self.dataset, {}, "early_reb", True)
        self.assertEqual(kinds, ("early_reb",))
        self.assertEqual(skipped, ["no-early"])
        self.assertEqual(len(samples), 1)
        self.assertEqual((samples[0]["num_speakers"], samples[0]["target_count"]), (3, 2))
        self.assertEqual(set(samples[0]["target_paths_by_type"]), {"early_reb"})

    def test_a_listed_reference_must_exist(self):
        """已登记早期声文件丢失时报告错误，禁止静默跳过。"""
        self.first_reference.unlink()
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            _prepare_samples(self.dataset, {}, "early_reb", True)

    @patch("scripts.inference.evaluate_realmc.evaluate_mixture_split", return_value={"status": "completed"})
    def test_entry_passes_early_and_both_chinese_recognizers(self, evaluate):
        """公共脚本按独立 YAML 调用原生评分入口。"""
        config = {**self.dataset, "language": "zh"}
        result = main(replace_sections={"datasets": [config]})
        self.assertEqual(result["status"], "completed")
        options = evaluate.call_args.kwargs
        self.assertEqual((options["reference_type"], options["language"]), ("early_reb", "zh"))
        self.assertEqual(options["asr"]["models"], ["whisper", "qwen"])
        self.assertTrue(options["skip_unreferenced"])
