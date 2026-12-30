"""检查 IPDNet2 的坐标、近场标签、空槽、目标匹配和独立训练学习率及模型复杂度。"""

import csv
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
import torch

from models.ssl.IPDNet2 import IPDNet2, IPDNet2ComplexityProfiler
from utils.data.dataloader_localization import LocalizationDataset, load_localization_data
from utils.evaluation.localization_metrics import LocalizationMetrics
from utils.inference.localization_decoder import build_localization_decoder, to_array_doa
from utils.losses.loss_localization import DPIPDLoss, SHLoss, build_localization_loss
from utils.training.optimizer_scheduler import OptimizerScheduler


MICS = [[0.02, 0.02, 0.], [-0.02, 0.02, 0.], [-0.02, -0.02, 0.], [0.02, -0.02, 0.]]


class LocalizationTest(unittest.TestCase):
    """用非原点阵心、负俯仰和五人场景验证接口。"""

    def test_alignment(self):
        """按样本号配对，检查音频维度、极轴约定和槽数不足时报错。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train").mkdir()
            row = ["004", "mix.wav", "[[0, -45], [270, 0]]", 2, 1]
            with (root / "train/train.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id", "mixture_path", "speaker_doas_deg", "num_speakers", "target_index"])
                writer.writerow(row)
            center = np.array([3., 4., 1.])
            scene = dict(array_center_m=center.tolist(), microphone_positions_m=(center + MICS).tolist(),
                         speaker_positions_m=[[3., 5., 0.], [2., 4., 1.]])
            meta = dict(sample_id="004", split="train", scene=scene, acoustics={"sound_speed": 343.},
                        audio_plan={"target_index": 1})
            (root / "synthesis_metadata.jsonl").write_text(json.dumps(meta) + "\n")
            sf.write(root / "train/mix.wav", np.zeros((320, 4)), 16000)
            opts = dict(max_sources=5, n_channels=4, sample_rate=16000)
            mics, records = load_localization_data(root, ["train"], opts, 343.)
            item = LocalizationDataset(
                csv_path=root / "train/train.csv", num_channels=4, max_sources=5, sample_rate=16000,
                length_in_seconds=.02, records=records["train"],
            )[0]
            self.assertEqual(item["mixture"].shape, (4, 320))
            self.assertEqual(item["target_index"], 1)
            np.testing.assert_allclose(mics, MICS)
            np.testing.assert_array_equal(item["xyz"][:2], [[0, 1, -1], [-1, 0, 0]])
            np.testing.assert_allclose(to_array_doa(item["doa"][:2]), [[0, 45], [270, 0]])
            with self.assertRaises(ValueError):
                load_localization_data(root, ["train"], dict(opts, max_sources=1), 343.)

    def test_pit_and_query(self):
        """验证五槽逐帧重排、空槽、非首目标与可微解码。"""
        loss = DPIPDLoss(MICS, n_fft=32, max_sources=5, elevation_range_deg=(0, 10))
        xyz = torch.tensor([[[1., 0., 0.], [0., 2., .1], [-1., 0., 0.], [0., -1., 0.], [1., 1., 0.]]])
        count = torch.tensor([5])
        q = loss.targets(xyz, count)
        padded = loss.targets(xyz, torch.tensor([2]))
        torch.testing.assert_close(padded[0, 2:], loss.empty.expand(3, -1, -1, -1))
        mirror = xyz.clone()
        mirror[..., 2].neg_()
        torch.testing.assert_close(q, loss.targets(mirror, count))
        estimate = torch.stack((q.flip(1), q.roll(2, 1)), 1).requires_grad_()
        value, track = loss.oracle_track(estimate, xyz, count, torch.tensor([1]))
        self.assertEqual(value.item(), 0.)
        torch.testing.assert_close(track, q[:, None, 1].flatten(2).expand(-1, 2, -1))
        loss.soft_query(track, temperature=.03).sum().backward()
        self.assertTrue(torch.isfinite(estimate.grad).all())
        self.assertGreater(estimate.grad.abs().sum().item(), 0.)

    def test_sh_decode(self):
        """验证 SH7 归一化、角度解码与有声槽检测。"""
        loss = SHLoss(max_sources=2, elevation_range_deg=(0., 10.))
        doa = torch.tensor([[[111., 5.], [0., 0.]]])
        count = torch.tensor([1])
        q = loss.targets(doa, count)[:, None]
        self.assertEqual(q.shape, (1, 1, 2, 128))
        detected, mask = loss.decode(q)
        torch.testing.assert_close(detected[0, 0, 0], doa[0, 0])
        self.assertEqual(mask.tolist(), [[[True, False]]])
        report = loss.doa_report(loss.doa_totals(q, doa, count))
        self.assertEqual(report["f1_at_deg"]["5"], 1.)

    def test_three_heads(self):
        """三种输出头均使用五槽和完整俯仰范围，独立解码与验证解码一致。"""
        config = {
            "network_config": dict(n_fft=32, sample_rate=16000, max_sources=5),
            "decoder": dict(elevation_range_deg=[0, 90], presence_mse=.4),
            "array_geometry": MICS, "loss": dict(sound_speed=343.),
        }
        for head in ("dpipd", "sh_bottleneck", "sh_direct"):
            with self.subTest(head=head):
                config["network_config"]["head"] = head
                loss = build_localization_loss(config)
                decoder = build_localization_decoder(config)
                self.assertEqual(len(decoder.angles), 32401)
                if head == "dpipd":
                    self.assertEqual(loss.reference_key, "xyz")
                    # 直接取已知方向的远场模板，避免近场路程差的偏移。
                    estimate = decoder.templates[80 * 360 + 243].reshape(1, 1, 1, 3, 16, 2)
                    estimate = estimate.expand(1, 1, 5, 3, 16, 2).clone()
                else:
                    self.assertEqual(loss.reference_key, "doa")
                    doa = torch.tensor([[[63., 80.]]]).expand(1, 5, 2)
                    estimate = loss.targets(doa, torch.tensor([5]))[:, None]
                estimate[:, :, 0] = decoder.empty
                located, detected, residual, empty = decoder(estimate)
                torch.testing.assert_close((located, detected), loss.decode(estimate))
                self.assertEqual(detected[0, 0].tolist(), [False, True, True, True, True])
                torch.testing.assert_close(located[0, 0, 4], torch.tensor([63., 80.]))
                self.assertAlmostEqual(residual[0, 0, 4].item(), 0., places=5)
                self.assertEqual(empty[0, 0, 0].item(), 0.)

    def test_valid_frames(self):
        """批内各样本分别归一化，填充帧不影响损失和梯度。"""
        loss = SHLoss(max_sources=1, elevation_range_deg=(0., 10.))
        doa = torch.tensor([[[90., 1.]], [[-30., 5.]]])
        count = torch.tensor([1, 1])
        prediction = loss.targets(doa, count)[:, None].repeat(1, 2, 1, 1)
        prediction[:, 1] = 0.
        prediction.requires_grad_()
        values = loss(prediction, doa, count, valid_frames=torch.tensor([1, 2]), reduction="none")
        torch.testing.assert_close(values, torch.tensor([0., .25]))
        values.sum().backward()
        self.assertEqual(prediction.grad[0, 1].abs().sum().item(), 0.)
        self.assertGreater(prediction.grad[1, 1].abs().sum().item(), 0.)

    def test_schedule(self):
        """核对公共调度器的首次更新、预热峰值、断点恢复及余弦衰减终值。"""
        opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=.001)
        settings = dict(type="warmup_cosine", warmup_ratio=.1, min_lr=1.e-6)
        sched = OptimizerScheduler(opt, settings, 312500)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 3.2e-8, places=14)
        state = sched.state_dict()
        for update, expected in ((31250, .001), (312500, 1.e-6)):
            sched.load_state_dict(dict(state, completed_updates=update - 2))
            sched.step_update()
            self.assertAlmostEqual(opt.param_groups[0]["lr"], expected, places=14)


class LocalizationMetricsTest(unittest.TestCase):
    """核对一对一匹配、有效帧、人数统计和跨样本汇总。"""

    def test_matching(self):
        """跨零点的命中误差与未截断大误差分别计算，排除最后一个无效帧。"""
        metrics = LocalizationMetrics()
        doa = torch.tensor([[[359., 0.], [180., 0.]]])
        observed = torch.tensor([[[[225., 0.], [1., 0.]], [[1., 0.], [359., 0.]]]])
        record = metrics.update(observed, torch.ones((1, 2, 2), dtype=torch.bool), doa,
                                torch.tensor([2]), valid_frames=torch.tensor([1]))
        self.assertEqual(record["valid_frames"], 1)
        self.assertEqual(record["matched_pairs"], 2)
        self.assertEqual(record["f1_5deg"], .5)
        self.assertEqual(record["error_gt_30deg"], .5)
        for key in ("mae_unthresholded_deg", "median_deg"):
            self.assertAlmostEqual(record[key], 23.5)
        self.assertAlmostEqual(record["mae_matched_5deg"], 2.)
        self.assertAlmostEqual(record["azimuth_mae_matched_5deg"], 2.)
        self.assertAlmostEqual(record["azimuth_mae_unthresholded_deg"], 23.5)
        self.assertEqual(record["count_correct_frames"], 1)

    def test_unthresholded_axes(self):
        """同一球面最优排列同时用于两轴，不能分别按方位和俯仰重排。"""
        truth = torch.tensor([[[359., 10.], [180., 50.]]])
        observed = torch.tensor([[[[200., 5.], [1., 55.]]]])
        row = LocalizationMetrics().update(observed, torch.ones((1, 1, 2), dtype=torch.bool),
                                           truth, torch.tensor([2]))
        self.assertEqual(row["azimuth_mae_unthresholded_deg"], 11.)
        self.assertEqual(row["elevation_mae_unthresholded_deg"], 45.)
        self.assertIsNone(row["elevation_mae_matched_5deg"])
        self.assertEqual(row["count_accuracy"], 1.)
        self.assertEqual(row["f1_5deg"], 0.)

    def test_frame_counts(self):
        """两条录音的有效长度不同，低估和高估均按帧计数，少报两人也只算一帧。"""
        truth = torch.zeros(2, 3, 2)
        observed = truth[:, None].expand(-1, 3, -1, -1)
        detected = torch.tensor([[[1, 1, 0], [1, 1, 1], [1, 1, 1]],
                                 [[0, 0, 0], [1, 1, 0], [1, 1, 0]]], dtype=torch.bool)
        row = LocalizationMetrics().update(observed, detected, truth, torch.tensor([1, 2]), torch.tensor([1, 3]))
        self.assertEqual(row["avg_true_count"], 1.75)
        self.assertEqual(row["avg_predicted_count"], 1.5)
        self.assertEqual(row["count_mae"], .75)
        self.assertEqual(row["count_correct_frames"], 2)
        self.assertEqual(row["count_underestimated_frames"], 1)
        self.assertEqual(row["count_overestimated_frames"], 1)
        self.assertEqual(row["count_accuracy"], .5)
        self.assertEqual(row["count_underestimation_rate"], .25)
        self.assertEqual(row["count_overestimation_rate"], .25)

    def test_aggregation(self):
        """比较按卡求和与逐样本复评，避免用每条 F1 的平均代替全量 F1。"""
        metrics = LocalizationMetrics()
        doa = torch.tensor([[[0., 0.], [0., 0.], [0., 0.]], [[0., 0.], [30., 0.], [60., 0.]]])
        observed = doa[:, None].clone()
        observed[0, 0, 0, 0] = 5.
        mask = torch.tensor([[[True, False, False]], [[False, False, False]]])
        count = torch.tensor([1, 3])
        rows = metrics.totals(observed, mask, doa, count, reduction="none")
        for i in range(2):
            subset = slice(i, i + 1)
            part = LocalizationMetrics().update(observed[subset], mask[subset], doa[subset], count[subset])
            metrics.merge(part)
        self.assertIsNone(part["mae_unthresholded_deg"])
        self.assertIsNone(part["azimuth_mae_unthresholded_deg"])
        self.assertIsNone(part["elevation_mae_unthresholded_deg"])
        self.assertIsNone(part["precision_5deg"])
        scores = metrics.compute()
        for key, value in metrics.report(rows.sum(0)).items():
            self.assertEqual(scores[key], value)
        self.assertEqual(scores["f1_5deg"], .4)
        self.assertEqual(scores["f1_3deg"], 0.)
        self.assertEqual(scores["count_mae"], 1.5)
        self.assertAlmostEqual(scores["p95_deg"], 5.)

    def test_long_recording(self):
        """跨块匹配长录音时不重复计数，也不把尾部填充帧算入评分。"""
        doa = torch.tensor([[[0., 0.]]])
        observed = doa[:, None].expand(1, 1100, 1, 2)
        valid = torch.ones(1, 1100, 1, dtype=torch.bool)
        row = LocalizationMetrics().update(observed, valid, doa, torch.tensor([1]), torch.tensor([523]))
        self.assertEqual(row["matched_pairs"], 523)
        self.assertEqual(row["valid_frames"], 523)
        self.assertEqual(row["count_correct_frames"], 523)
        self.assertEqual(row["f1_5deg"], 1.)

    def test_duplicate_predictions(self):
        """两个相邻预测不能同时命中同一真值，非配对预测计入误检。"""
        doa = torch.tensor([[[0., 0.], [0., 0.]]])
        observed = torch.tensor([[[[-2., 0.], [1., 0.]]]])
        valid = torch.tensor([[[True, True]]])
        record = LocalizationMetrics().update(observed, valid, doa, torch.tensor([1]))
        self.assertEqual(record["recall_5deg"], 1.)
        self.assertEqual(record["precision_5deg"], .5)
        self.assertEqual(record["far"], 1.)
        self.assertEqual(record["matched_pairs"], 1)
        self.assertAlmostEqual(record["mae_unthresholded_deg"], 1.)


@unittest.skipUnless(find_spec("mamba_ssm") and find_spec("ptflops"), "复杂度统计需 mamba_ssm 和 ptflops")
class IPDNet2ComplexityTest(unittest.TestCase):
    """核对三种输出头、主干池化位置及按批量缩放的复杂度。"""

    def test_heads(self):
        """对照 Array B 五槽模型在完整前向中逐层记录的 1 秒计数。"""
        reference = {
            "dpipd": (9_606_156_672, 8_055_034),
            "sh_bottleneck": (9_557_700_480, 9_106_480),
            "sh_direct": (9_567_088_512, 10_384_304),
        }
        for head, (macs, params) in reference.items():
            with self.subTest(head=head):
                model = IPDNet2(variant="large", max_sources=5, head=head)
                stats = IPDNet2ComplexityProfiler(model).profile()
                self.assertEqual(stats["total_macs"], macs)
                self.assertEqual(stats["total_params"], params)
                self.assertEqual(stats["narrow_band_macs"], 7_506_100_224)
                self.assertTrue(model.training)
                self.assertFalse(any(hasattr(m, "__flops__") for m in model.modules()))

    def test_time_pool_and_batch(self):
        """small 在首层后池化，四秒输入不能直接按一秒结果乘四。"""
        model = IPDNet2(variant="small", max_sources=5)
        stats = IPDNet2ComplexityProfiler(model, n_samples=64000, batch_size=2).profile()
        self.assertEqual(stats["total_macs"], 2 * 2_928_388_352)
        self.assertEqual(stats["total_params"], 1_346_394)
        with self.assertRaises(ValueError):
            IPDNet2ComplexityProfiler(model, n_samples=512)
        with self.assertRaises(ValueError):
            IPDNet2ComplexityProfiler(model, batch_size=0)
        with self.assertRaises(ValueError):
            IPDNet2(variant="small", head="sh_direct")


if __name__ == "__main__":
    unittest.main()
