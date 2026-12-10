"""核验实录评测入口与冻结模型输出采用相同的样本标识。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts.inference.evaluate_realmc import main
from utils.inference.inference_data import waveform_sha256
from utils.inference.inference_engine import _staged_dse_output
from utils.inference.inference_output import publish_output, write_pcm16_flac


class RealMCInferenceOutputTest(unittest.TestCase):
    """覆盖实录入口的协调路径及历史、当前冻结音频的发布。"""

    @patch("utils.inference.inference_launcher._launch_frozen_tool", return_value={"status": "completed"})
    def test_realmc_entry_selects_sample_ids(self, launch):
        """逐方向入口应把实录命名规则传给当前协调器。"""
        with TemporaryDirectory() as directory:
            experiment = Path(directory)
            (experiment / "config.yaml").write_text("task: extraction_3d\n", encoding="utf-8")
            result = main(overrides={"mode": "infer", "experiment_dir": str(experiment)})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(launch.call_args.kwargs["dse_doa_entry"].name, "infer_doa_separation.py")
        self.assertTrue(launch.call_args.kwargs["use_sample_ids"])

    def test_publish_frozen_predictions_keeps_sample_ids_and_reference_slots(self):
        """当前 FLAC 与历史 WAV 均按原片段 ID 和说话人槽位发布。"""
        sample = {"sample_id": "02_0023", "target_indices": [2], "target_count": 1,
                  "sample_rate": 16000, "num_samples": 64}
        waveform = np.full(64, 512, dtype=np.int16)
        for folder, extension, use_sample_ids, expected in (
            ("model_output", "flac", True, "02_0023_est_02.flac"),
            ("model", "wav", True, "02_0023_est_02.flac"),
            ("model_output", "flac", False, "1_est_02.flac"),
        ):
            with self.subTest(folder=folder, extension=extension, use_sample_ids=use_sample_ids):
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    source = root / folder / "audio" / f"1_est_02.{extension}"
                    source.parent.mkdir(parents=True)
                    if extension == "flac":
                        write_pcm16_flac(source, waveform, 16000)
                    else:
                        sf.write(source, waveform, 16000, subtype="PCM_16")
                    rows = [{
                        "sample_id": sample["sample_id"], "prediction_index": 0, "prediction_count": 1,
                        "mixture_path": "mixture/02_0023_mix.wav", "prediction_path": str(source),
                        "sample_rate": 16000, "num_samples": len(waveform),
                        "waveform_sha256": waveform_sha256(waveform.astype(np.float32) / 32768),
                        "output_peak": 512 / 32768, "clipped_samples": 0,
                    }]
                    staged = _staged_dse_output(root, folder, rows, [sample], use_sample_ids=use_sample_ids)
                    indexed = publish_output(staged, root / "published", rows, [sample])
                    published = Path(indexed[sample["sample_id"]][0]["prediction_path"])
                    self.assertEqual(published.name, expected)
                    actual, rate = sf.read(published, dtype="int16")
                    self.assertEqual(rate, 16000)
                    np.testing.assert_array_equal(actual, waveform)


if __name__ == "__main__":
    unittest.main()
