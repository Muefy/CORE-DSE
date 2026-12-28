"""检查定位任务的有效帧、汇总指标与公共权重管理，兼顾已有语音实验。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.training import train_3D_ssl as entry
from utils.evaluation.localization_metrics import LocalizationMetrics
from utils.losses.loss_localization import SHLoss
from utils.tasks.task_localization import LocalizationTask
from utils.training.checkpoint_manager import CheckpointManager, resolve_checkpoint
from utils.training.training_logger import _console_epoch_summary, _tensorboard_items


class LocalizationTrainingTest(unittest.TestCase):
    """使用短输入和临时权重池检查训练接口，无需 CUDA 或 Mamba。"""

    def test_training_config(self):
        """逐头加载项目 YAML，核对冻结几何、数据规则和非法参数拒绝。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            scene = {"array_center_m": [0., 0., 0.],
                     "microphone_positions_m": [[i * .01, 0., 0.] for i in range(8)]}
            metadata = {"scene": scene, "acoustics": {"sound_speed": 343.}}
            (root / "synthesis_metadata.jsonl").write_text(json.dumps(metadata), encoding="utf-8")

            def load(**overrides):
                """仅校验配置，不启动任何进程或训练任务。"""
                return entry.load_training_config(
                    entry.args["config_path"], entry.Model, entry.Dataset, entry.Loss, "localization_3d",
                    overrides={"data_root": folder, "exp_root": str(root / "outputs"), **overrides},
                )

            self.assertEqual(load()["network_config"]["head"], "dpipd")
            for head in ("dpipd", "sh_bottleneck", "sh_direct"):
                cfg = load(network_config={"head": head})
                self.assertEqual(cfg["array_geometry"], scene["microphone_positions_m"])
                self.assertEqual(cfg["train_dataset"]["max_sources"], 5)
                self.assertEqual(cfg["decoder"]["elevation_range_deg"], [0, 90])
            for bad in ({"network_config": {"variant": "small", "head": "sh_direct"}},
                        {"runtime": {"unknown": True}}, {"metrics": {"tolerances_deg": [1, 3]}},
                        {"train_dataset": {"num_channels": 6}}, {"loss": {"sound_speed": 340.}},
                        {"runtime": {"resume_path": folder, "init_checkpoint": folder}}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load(**bad)

    def test_source_frames(self):
        """第一条只有一帧一人命中，第二条两帧两人全漏，整体 F1 为 1/3。"""
        model = torch.nn.Identity()
        model.n_fft, model.hop_length, model.time_pool = 512, 256, 5
        loss = SHLoss(max_sources=2, elevation_range_deg=(0, 3))
        task = LocalizationTask(model, loss, device="cpu", precision="fp32")
        batch = {
            "sample_id": ["one", "two"], "mixture": torch.randn(2, 8, 2304),
            "valid_lengths": torch.tensor([1024, 2304]), "count": torch.tensor([1, 2]),
            "doa": torch.tensor([[[30., 2.], [0., 0.]], [[45., 1.], [90., 2.]]]),
        }
        torch.testing.assert_close(task(batch), batch["mixture"].transpose(1, 2))
        prediction = torch.zeros(2, 2, 2, 128)
        prediction[0, 0] = loss.targets(batch["doa"], batch["count"])[0]
        prediction[0, 1] = 100.  # 无效帧既不能贡献损失，也不能增加漏检或误检。
        losses, _ = task.objective(prediction, batch)
        self.assertEqual(losses.shape, (2,))
        self.assertEqual(losses[0].item(), 0.)
        self.assertGreater(losses[1].item(), 0.)
        metrics = LocalizationMetrics()
        rows = task.validation_rows(prediction, batch, metrics)
        for row, value in zip(rows, losses.tolist()):
            row["loss"] = value
        scores, groups = task.validation_scores(rows, metrics)
        self.assertEqual(scores["source_frames"], 5)
        self.assertAlmostEqual(scores["f1_5deg"], 1 / 3)
        self.assertEqual(groups["by_num_speakers"]["1"]["f1_5deg"], 1.)
        self.assertIsNone(groups["by_num_speakers"]["2"]["mae_matched_5deg"])
        self.assertEqual(groups["validation_sources"], 3)
        batch["valid_lengths"][0] -= 1
        with self.assertRaises(ValueError):
            task(batch)

    def test_rankings_and_history(self):
        """验证定位双榜、同分优先早轮、周期权重和自动评估恢复时的权重保留。"""
        with TemporaryDirectory() as directory:
            manager = CheckpointManager(directory, keep_top_k=1, total_epochs=4,
                                        checkpoint_interval_ratio=.5, task="localization_3d")
            for epoch, f1 in enumerate((.9, .8, .9, .7), 1):
                scores = {"loss": 1 / epoch, "f1_5deg": f1}
                rankings = manager.save_epoch(epoch, {"value": torch.tensor(epoch)}, {}, scores)
            self.assertNotIn("pesq", rankings)
            self.assertEqual([row["epoch"] for row in rankings["periodic"]], [2, 4])
            self.assertEqual(CheckpointManager(directory).load_progress()["rankings"], rankings)
            self.assertEqual(resolve_checkpoint(directory).name, "best_model_epoch_004.tar")
            self.assertEqual(resolve_checkpoint(directory, "f1_5deg").name, "model_epoch_001.tar")
            self.assertFalse((manager.directory / "model_epoch_003.tar").exists())
            record = {"epoch": 4, "valid_loss": .25, "f1_5deg": .7, "mae_matched_5deg": None}
            self.assertIn("F1@5°", _console_epoch_summary(record, rankings))
            tags = dict(_tensorboard_items(record))
            self.assertEqual(tags["02_Localization/01_f1_5deg"], .7)
            self.assertFalse(any("mae_matched" in tag for tag in tags))

    def test_speech_rankings(self):
        """原语音任务仍保留三个榜单、终端指标及原有 TensorBoard 标签。"""
        with TemporaryDirectory() as directory:
            manager = CheckpointManager(directory, task="extraction_3d")
            scores = {"loss": .1, "pesq": 2.5, "si_sdr": 8.}
            rankings = manager.save_epoch(1, {"value": torch.tensor(1)}, {}, scores)
            self.assertNotIn("f1_5deg", rankings)
            for key in scores:
                self.assertEqual(resolve_checkpoint(directory, key).name, "best_model_epoch_001.tar")
            with self.assertRaises(ValueError):
                resolve_checkpoint(directory, "f1_5deg")
            record = {"epoch": 1, "valid_loss": .1, "pesq": 2.5, "si_sdr": 8.}
            self.assertNotIn("F1", _console_epoch_summary(record, rankings))
            self.assertEqual(dict(_tensorboard_items(record)), {
                "01_Loss/01_valid_loss": .1, "02_Quality/01_si_sdr": 8., "02_Quality/02_pesq": 2.5,
            })


if __name__ == "__main__":
    unittest.main()
