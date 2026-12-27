"""检查 IPDNet2 的坐标、近场标签、空槽、目标匹配和独立训练学习率。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
import torch

from scripts.training.train_IPDNet2_ArrayB import build_scheduler
from utils.data.dataloader_localization import LocalizationDataset, load_localization_data
from utils.losses.loss_localization import DPIPDLoss, SHLoss, to_array_doa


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
            item = LocalizationDataset(root, "train", records["train"], opts, .02)[0]
            self.assertEqual(item["waveform"].shape, (320, 4))
            self.assertEqual(item["target_index"], 1)
            np.testing.assert_allclose(mics, MICS)
            np.testing.assert_array_equal(item["xyz"][:2], [[0, 1, -1], [-1, 0, 0]])
            np.testing.assert_allclose(to_array_doa(torch.tensor(item["doa"][:2])), [[0, 45], [270, 0]])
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

    def test_schedule(self):
        """核对首步、预热结束及余弦衰减终值。"""
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=.001)
        sched = build_scheduler(opt, dict(type="warmup_cosine", warmup_ratio=.1, min_lr=1.e-6), 250000)
        multiplier = sched.lr_lambdas[0]
        self.assertAlmostEqual(opt.param_groups[0]["lr"], .000001)
        self.assertAlmostEqual(multiplier(25000), 1.)
        self.assertAlmostEqual(multiplier(250000), .001)


if __name__ == "__main__":
    unittest.main()
