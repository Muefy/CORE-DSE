"""验证中文 CER 与既有英文评测共用同一批量入口和报表。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from utils.evaluation.asr_config import asr_resource_identity, normalize_asr_language
from utils.evaluation.asr_runtime import _chinese_normalizer
from utils.evaluation.evaluation_output import summarize_metrics, write_mixture_reports
from utils.evaluation.metric_suite import MetricSuite
from utils.evaluation.report_migration import _mixture_plan, _samples
from utils.evaluation.speaker_text_metrics import character_error_counts


def _cer_row(index, *, value=25, reference_chars=4, substitutions=1, status="ok"):
    """构造一个可核验的逐目标 CER 记录。"""
    return {"sample_id": "scene", "target_index": index, "prediction_index": 0,
            "metric": "CER (%, Whisper)", "value": value, "status": status,
            "reason": "", "reference_chars": reference_chars, "substitutions": substitutions,
            "deletions": 0, "insertions": 0}


class _Recognizer:
    """记录转录请求分组并返回各语言的固定文本。"""

    def __init__(self):
        self.calls = []

    def transcribe_batch(self, waves, sample_rate, *, language="en"):
        """记录每次解码使用的语言和批量大小。"""
        self.calls.append((language, len(waves), sample_rate))
        return {"whisper": [language] * len(waves), "qwen": [language] * len(waves)}


class TestRealMCEvaluationText(unittest.TestCase):
    """覆盖语言校验、字数加权、部分失败和双模型缓存。"""

    def test_chinese_normalization_and_identity(self):
        normalize = _chinese_normalizer()
        self.assertEqual(normalize(" 兩個Ａ１２、很好！ "), "两个a12很好")
        counts = character_error_counts("兩個 Ａ１，甚好！", "两个a1挺好", normalize)
        self.assertEqual((counts["reference_chars"], counts["substitutions"]), (6, 1))
        self.assertEqual(asr_resource_identity(language="zh")["normalizer"]["name"], "zh_cer_v1")
        self.assertIn("normalizer_sha256", asr_resource_identity())
        with self.assertRaisesRegex(ValueError, "language"):
            normalize_asr_language("fr")

    def test_partial_chinese_targets_still_count(self):
        sample = {"sample_id": "scene", "target_count": 2, "num_speakers": 3, "language": "zh"}
        rows = [_cer_row(0), _cer_row(1, status="not_applicable")]
        total, *_ = summarize_metrics("RealMC", [sample], rows)
        self.assertEqual((total["mean"], total["total_edits"], total["reference_chars"]), (25, 1, 4))
        self.assertEqual((total["valid_targets"], total["not_applicable_targets"]), (1, 1))
        english_total, *_ = summarize_metrics("SimMC", [dict(sample, language="en")], rows)
        self.assertIsNone(english_total["mean"])
        self.assertNotIn("reference_chars", english_total)

    def test_cer_weighted_by_reference_length(self):
        sample = {"sample_id": "scene", "target_count": 2, "num_speakers": 3, "language": "zh"}
        rows = [_cer_row(0), _cer_row(1, value=50, reference_chars=6, substitutions=3)]
        total, *_ = summarize_metrics("RealMC", [sample], rows)
        self.assertEqual((total["mean"], total["total_edits"], total["reference_chars"]), (40, 4, 10))

    def test_mixture_report_contains_chinese_coverage_and_cer(self):
        sample = {"sample_id": "scene", "target_count": 2, "num_speakers": 3, "language": "zh"}
        rows = [_cer_row(0), _cer_row(1, status="failed")]
        with tempfile.TemporaryDirectory() as directory:
            write_mixture_reports(directory, "RealMC", [sample], {"early_reb": []}, [], rows, [])
            root = Path(directory)
            self.assertIn("CER (%, Whisper): 25.00", (root / "overall.txt").read_text())
            self.assertIn("total_edits,reference_chars", (root / "metrics/shared/summary.csv").read_text())
            self.assertFalse((root / "metrics/direct").exists())

    def test_report_regeneration_keeps_language_and_supervised_target_count(self):
        sample = {"sample_id": "scene", "target_count": 2, "num_speakers": 3, "language": "zh"}
        rows = [_cer_row(0), _cer_row(1, status="failed")]
        self.assertEqual(_samples({"evaluation_samples": [sample]}, rows), [sample])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test.csv").write_text(
                'sample_id,target_paths,num_speakers\n'
                'scene,"[""a.wav"",""b.wav""]",3\n'
                'skip,[],3\n', encoding="utf-8",
            )
            write_mixture_reports(root, "RealMC", [sample], {"early_reb": []}, [], rows, [])
            reports, _ = _mixture_plan(root, {"language": "zh", "skipped_no_reference": ["skip"]}, {"text": {"cer": True}})
            self.assertIn("CER (%, Whisper): 25.00", reports["overall.txt"].decode())

    def test_batch_cache_distinguishes_languages(self):
        suite = MetricSuite.__new__(MetricSuite)
        suite._batch_results = {"same-waveform": {}}
        suite._timings = {}
        suite.device = torch.device("cpu")
        suite.metrics = {"text": {"cer": True}}
        asr = _Recognizer()
        suite.speech_metrics = {"asr": asr}
        suite.asr_models = ("whisper", "qwen")
        suite._prepare_asr_batch([
            ("same-waveform", {"references": [
                {"transcript": "speaker one"}, {"transcript": "说话人二", "language": "zh"},
                {"transcript": "说话人三", "language": "zh"},
            ]}),
        ], [np.zeros(16000, dtype=np.float32)])
        self.assertEqual(asr.calls, [("en", 1, 16000), ("zh", 1, 16000)])
        self.assertEqual(suite._batch_results["same-waveform"], {
            "asr:en:whisper": "en", "asr:en:qwen": "en",
            "asr:zh:whisper": "zh", "asr:zh:qwen": "zh",
        })


if __name__ == "__main__":
    unittest.main()
