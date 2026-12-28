"""用 CPU 上的一条增强样本验证公共训练引擎沿用波形任务的数据和断点格式。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from utils.data.batch_adapter import collate_batch
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.data.dataloader_enhancement import EnhancementDataset
from utils.tasks.task_enhancement import EnhancementTask
from utils.training.optimizer_scheduler import OptimizerScheduler, create_optimizer
from utils.training.training_engine import TrainingEngine


class TrainingEngineTest(unittest.TestCase):
    """单步更新后重新组装训练组件，验证模型、优化器、历史和采样进度。"""

    def test_waveform_update_and_reload(self):
        """只隔离实验冻结和外部语音指标，沿用公共数据加载、训练、验证和保存逻辑。"""
        with TemporaryDirectory() as folder, patch("torch.cuda.is_available", return_value=False):
            root = Path(folder)
            signal = torch.linspace(-.5, .5, 160)
            sf.write(root / "mix.wav", signal.numpy(), 16000)
            sf.write(root / "target.wav", (signal * .5).numpy(), 16000)
            index = root / "index.csv"
            index.write_text('sample_id,mixture_path,target_paths\nexample,mix.wav,"[""target.wav""]"\n',
                             encoding="utf-8")
            data = dict(csv_path=str(index), num_channels=1, length_in_seconds=.01)
            config = {
                "task": "enhancement", "network": "conv", "network_config": {}, "loss": {}, "exp_info": "",
                "train_dataset": data, "validation_dataset": dict(data, train=False),
                "optimizer": dict(type="Adam", lr=.001),
                "scheduler": dict(type="warmup_cosine", min_lr=.00001, warmup_ratio=0.),
                "trainer": dict(global_batch_size=1, micro_batch_size=1, epochs=1, keep_top_k=3,
                                samples_per_epoch=1, clip_grad_norm=3.),
                "runtime": dict(seed=10, deterministic=False, resume_path=None, tensorboard=False, log_interval=1),
            }

            def build_engine():
                """新建单通道增强模型和独立随机流，固定质量分数便于检查日志。"""
                model = torch.nn.Conv1d(1, 1, 1, bias=False)
                torch.nn.init.zeros_(model.weight)
                task = EnhancementTask(model, torch.nn.MSELoss())
                train = EnhancementDataset(**config["train_dataset"])
                valid = EnhancementDataset(**config["validation_dataset"])
                training = DataLoader(train, batch_sampler=GlobalBatchSampler(train, 1, 1, samples_per_epoch=1),
                                      generator=torch.Generator(), collate_fn=collate_batch)
                validation = DataLoader(valid, batch_sampler=ValidationBatchSampler(valid, 1),
                                        generator=torch.Generator(), collate_fn=collate_batch)
                optimizer = create_optimizer(model.parameters(), config["optimizer"])
                scheduler = OptimizerScheduler(optimizer, config["scheduler"], total_updates=1)
                metrics = Mock()
                metrics.evaluate.return_value = [dict(sample_id="example", num_speakers=None, target_count=1,
                                                      pesq_eligible=True, pesq=2.5, si_sdr=8.)]
                return TrainingEngine(config, task, task, training, validation, optimizer, scheduler, metrics, __file__)

            with patch.multiple("utils.training.training_engine", create_experiment=Mock(return_value=root),
                                validate_resume_code=Mock(), record_model_backend=Mock(),
                                record_resume=Mock(), report_queue_experiment=Mock()):
                engine = build_engine()
                engine.fit()
                self.assertGreater(engine.task.model.weight.item(), 0.)
                self.assertEqual(engine.history[0]["train_target_queries"], 1)
                self.assertEqual(engine.history[0]["by_num_speakers"]["unknown"]["pesq"], 2.5)
                self.assertNotIn("f1_5deg", engine.history[0])
                config["runtime"]["resume_path"] = str(root)
                restored = build_engine()
                self.addCleanup(restored.logger.close)
                restored.fit()
                torch.testing.assert_close(restored.task.model.weight, engine.task.model.weight)
                self.assertEqual(restored.scheduler.completed_updates, 1)
                self.assertEqual(restored.optimizer.state[restored.task.model.weight]["step"].item(), 1)
                self.assertEqual(restored.sampler.epoch, 1)
                self.assertEqual(restored.history, engine.history)
                self.assertEqual(len((root / "logs/history.csv").read_text(encoding="utf-8").splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
