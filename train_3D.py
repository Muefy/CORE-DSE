"""训练以三维目标方向为条件的 CORE-DSE 模型，并保存检查点与验证结果。"""

import os
import torch
import random
import shutil
import argparse
import numpy as np
from datetime import datetime
from pathlib import Path
from omegaconf import OmegaConf
from tqdm import tqdm
from glob import glob
from pesq import PesqError, pesq
from joblib import Parallel, delayed
import soundfile as sf
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from utils.distributed_utils import reduce_value

from models.SpatialNet_CORE import CORE as Model

from utils.loss_factory import HybridLoss as Loss
from utils.dataloader_3D import LibriSpeechJoint3DDataset as Dataset
from utils.scheduler import LinearWarmupCosineAnnealingLR as WarmupLR

# 固定随机种子，便于复现实验。
seed = 10
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


def run(rank, config, args):
    """初始化当前进程的模型与数据流，并执行训练和资源清理。"""
    if args.world_size > 1:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12352"
        torch.cuda.set_device(rank)
        process_device = torch.device("cuda", rank)
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=args.world_size,
            device_id=process_device,
        )
        dist.barrier(device_ids=[rank])
        if rank == 0:
            print(f"[DDP] NCCL barrier passed: world_size={args.world_size}", flush=True)

    args.rank = rank
    args.device = torch.device("cuda", rank)

    collate_fn = Dataset.collate_fn if hasattr(Dataset, "collate_fn") else None
    shuffle = False if args.world_size > 1 else True

    train_dataset = Dataset(**config["train_dataset"])
    train_sampler = (
        torch.utils.data.distributed.DistributedSampler(train_dataset)
        if args.world_size > 1
        else None
    )
    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        **config["train_dataloader"],
        shuffle=shuffle,
        collate_fn=collate_fn,
    )

    validation_dataset = Dataset(**config["validation_dataset"])
    validation_sampler = (
        torch.utils.data.distributed.DistributedSampler(validation_dataset)
        if args.world_size > 1
        else None
    )
    validation_dataloader = torch.utils.data.DataLoader(
        dataset=validation_dataset,
        sampler=validation_sampler,
        **config["validation_dataloader"],
        shuffle=False,
        collate_fn=collate_fn,
    )

    if "network_config" in config:
        model = Model(**config["network_config"]).to(args.device)
    else:
        model = Model().to(args.device)

    if args.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    optimizer = torch.optim.Adam(params=model.parameters(), **config["optimizer"])

    scheduler = WarmupLR(optimizer, **config["scheduler"]["kwargs"])

    loss_func = Loss(**config["loss"]).to(args.device)

    trainer = Trainer(
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_func=loss_func,
        train_dataloader=train_dataloader,
        validation_dataloader=validation_dataloader,
        train_sampler=train_sampler,
        args=args,
    )

    try:
        trainer.train()
    finally:
        if args.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


class Trainer:
    """管理训练、验证、日志记录与模型检查点。"""
    def __init__(
        self,
        config,
        model,
        optimizer,
        scheduler,
        loss_func,
        train_dataloader,
        validation_dataloader,
        train_sampler,
        args,
    ):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_func = loss_func
        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader
        self.train_sampler = train_sampler
        self.rank = args.rank
        self.device = args.device
        self.world_size = args.world_size

        config["DDP"]["world_size"] = args.world_size
        self.trainer_config = config["trainer"]
        self.epochs = self.trainer_config["epochs"]
        self.save_checkpoint_interval = self.trainer_config["save_checkpoint_interval"]
        self.clip_grad_norm_value = self.trainer_config["clip_grad_norm_value"]
        self.resume = self.trainer_config["resume"]
        default_pesq_jobs = max(1, min(4, (os.cpu_count() or 1) // self.world_size))
        self.pesq_n_jobs = int(
            self.trainer_config.get("pesq_n_jobs", default_pesq_jobs)
        )
        if self.pesq_n_jobs < 1:
            raise ValueError("trainer.pesq_n_jobs必须大于或等于1")

        self.start_epoch = 1
        self.best_score = -float("inf")
        self.state_dict_best = None

        if not self.resume:
            self.exp_path = (
                self.trainer_config["exp_path"]
                + "_"
                + datetime.now().strftime("%Y-%m-%d-%Hh%Mm")
            )
        else:
            self.exp_path = self.trainer_config["resume_path"]

        self.log_path = os.path.join(self.exp_path, "logs")
        self.checkpoint_path = os.path.join(self.exp_path, "checkpoints")
        self.code_path = os.path.join(self.exp_path, "codes")
        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.code_path, exist_ok=True)

        if self.rank == 0:
            data = OmegaConf.create(config)
            OmegaConf.save(data, os.path.join(self.exp_path, "config.yaml"))
            shutil.copy2(__file__, os.path.join(self.code_path, "train.py"))
            shutil.copytree(
                Path(__file__).parent / "models",
                Path(self.code_path) / "models",
                dirs_exist_ok=True,
            )
            self.writer = SummaryWriter(self.log_path)
            if self.resume is False:
                info_path = os.path.join(self.exp_path, "README.md")
                exp_info = self.config["exp_info"]
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write("# 实验说明：\n\n")
                    f.write(str(exp_info))
                    f.write("\n")

        if self.resume:
            self._resume_checkpoint()
        else:
            if self.rank == 0:
                self.config["trainer"]["train_start_time"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                OmegaConf.save(self.config, os.path.join(self.exp_path, "config.yaml"))

    def get_latest_exp_path(self, base_path):
        """获取最新的实验目录路径"""
        parent_dir = os.path.dirname(base_path)
        base_name = os.path.basename(base_path)

        if not os.path.exists(parent_dir):
            return None

        exp_dirs = [
            d
            for d in os.listdir(parent_dir)
            if os.path.isdir(os.path.join(parent_dir, d)) and d.startswith(base_name)
        ]

        if not exp_dirs:
            return None

        exp_dirs.sort(reverse=True)
        return os.path.join(parent_dir, exp_dirs[0])

    def _set_train_mode(self):
        """设置模型为训练模式"""
        self.model.train()

    def _set_eval_mode(self):
        """设置模型为评估模式"""
        self.model.eval()

    def _save_checkpoint(self, epoch, score):
        """保存当前模型的检查点"""
        model_dict = (
            self.model.module.state_dict()
            if self.world_size > 1
            else self.model.state_dict()
        )
        state_dict = {
            "epoch": epoch,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "model": model_dict,
        }

        torch.save(
            state_dict,
            os.path.join(self.checkpoint_path, f"model_{str(epoch).zfill(3)}.tar"),
        )

        if score is not None and score > self.best_score:
            self.state_dict_best = state_dict.copy()
            self.best_score = score

    def _resume_checkpoint(self):
        """恢复训练时，加载最新的检查点"""
        latest_checkpoints = sorted(
            glob(os.path.join(self.checkpoint_path, "model_*.tar"))
        )[-1]

        checkpoint = torch.load(latest_checkpoints, map_location=self.device)

        self.start_epoch = checkpoint["epoch"] + 1
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint["model"])
        else:
            self.model.load_state_dict(checkpoint["model"])

    def _train_epoch(self, epoch):
        """训练一个epoch"""
        total_loss = 0

        if hasattr(self.train_dataloader.dataset, "sample_data_per_epoch"):
            self.train_dataloader.dataset.sample_data_per_epoch()

        self.train_bar = tqdm(self.train_dataloader, ncols=110)

        for step, (noisy, clean, target_dir) in enumerate(self.train_bar, 1):
            noisy = noisy.to(self.device)
            clean = clean.to(self.device)
            target_dir = target_dir.to(self.device)

            enhanced = self.model(noisy, target_dir)

            if len(enhanced.shape) > 2:
                enhanced = enhanced[:, 0, :]

            loss = self.loss_func(enhanced, clean)
            if self.world_size > 1:
                loss = reduce_value(loss)
            total_loss += loss.item()

            self.train_bar.desc = "   train[{}/{}][{}]".format(
                epoch,
                self.epochs,
                datetime.now().strftime("%Y-%m-%d-%H:%M"),
            )
            self.train_bar.postfix = "train_loss={:.3f}".format(total_loss / step)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.clip_grad_norm_value
            )
            self.optimizer.step()

            if self.config["scheduler"]["update_interval"] == "step":
                self.scheduler.step()

        if self.world_size > 1 and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        if self.rank == 0:
            self.writer.add_scalars(
                "lr", {"lr": self.optimizer.param_groups[0]["lr"]}, epoch
            )
            self.writer.add_scalars(
                "train_loss", {"train_loss": total_loss / step}, epoch
            )

    @torch.inference_mode()
    def _validation_epoch(self, epoch):
        """验证一个epoch"""
        total_loss = 0
        total_pesq_score = 0.0
        total_pesq_count = 0
        total_pesq_failed = 0

        self.validation_bar = tqdm(self.validation_dataloader, ncols=123)
        for step, (noisy, clean, target_dir) in enumerate(self.validation_bar, 1):
            noisy = noisy.to(self.device)
            clean = clean.to(self.device)
            target_dir = target_dir.to(self.device)

            enhanced = self.model(noisy, target_dir)

            if len(enhanced.shape) > 2:
                enhanced = enhanced[:, 0, :]

            loss = self.loss_func(enhanced, clean)
            if self.world_size > 1:
                loss = reduce_value(loss)
            total_loss += loss.item()

            clean = clean.cpu().numpy()
            enhanced = enhanced.detach().cpu().numpy()
            pesq_results = Parallel(n_jobs=self.pesq_n_jobs)(
                delayed(pesq)(
                    16000,
                    c,
                    e,
                    "wb",
                    on_error=PesqError.RETURN_VALUES,
                )
                for c, e in zip(clean, enhanced)
            )  # PESQ 失败时可能返回负错误码，而不抛出异常。
            valid_pesq_scores = [
                float(score)
                for score in pesq_results
                if np.isfinite(score) and score >= 0
            ]
            total_pesq_score += sum(valid_pesq_scores)
            total_pesq_count += len(pesq_results)
            total_pesq_failed += len(pesq_results) - len(valid_pesq_scores)
            total_pesq_valid = total_pesq_count - total_pesq_failed
            pesq_score = (
                total_pesq_score / total_pesq_valid if total_pesq_valid > 0 else None
            )


            self.validation_bar.desc = "validate[{}/{}][{}]".format(
                epoch,
                self.epochs,
                datetime.now().strftime("%Y-%m-%d-%H:%M"),
            )
            pesq_text = "N/A" if pesq_score is None else f"{pesq_score:.4f}"
            self.validation_bar.postfix = "valid_loss={:.3f}, pesq={}".format(
                total_loss / step,
                pesq_text,
            )

        if (self.world_size > 1) and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        # 按全局有效样本数计算 PESQ 均值，排除失败结果。
        pesq_statistics = torch.tensor(
            [total_pesq_score, total_pesq_count, total_pesq_failed],
            dtype=torch.float64,
            device=self.device,
        )
        if self.world_size > 1:
            dist.all_reduce(pesq_statistics, op=dist.ReduceOp.SUM)
        total_pesq_score = pesq_statistics[0].item()
        total_pesq_count = int(pesq_statistics[1].item())
        total_pesq_failed = int(pesq_statistics[2].item())
        total_pesq_valid = total_pesq_count - total_pesq_failed
        pesq_score = (
            total_pesq_score / total_pesq_valid if total_pesq_valid > 0 else None
        )
        pesq_failure_rate = total_pesq_failed / max(total_pesq_count, 1)

        if self.rank == 0:
            validation_metrics = {
                "val_loss": total_loss / step,
                "pesq_failure_rate": pesq_failure_rate,
            }
            if pesq_score is not None:
                validation_metrics["pesq"] = pesq_score
            self.writer.add_scalars("val_loss", validation_metrics, epoch)
            if total_pesq_failed > 0:
                print(
                    "[PESQ] 本轮失败样本：{}/{}，负错误码未计入平均值；"
                    "本轮PESQ不参与模型选择。".format(
                        total_pesq_failed, total_pesq_count
                    )
                )

        selection_score = pesq_score if total_pesq_failed == 0 else None
        return total_loss / step, selection_score

    def train(self):
        """训练过程"""
        if self.resume:
            self._resume_checkpoint()

        for epoch in range(self.start_epoch, self.epochs + 1):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            self._set_train_mode()
            self._train_epoch(epoch)

            self._set_eval_mode()
            valid_loss, score = self._validation_epoch(epoch)

            if self.config["scheduler"]["update_interval"] == "epoch":
                if self.config["scheduler"]["use_plateau"]:
                    if score is not None:
                        self.scheduler.step(score)  # 仅在整轮 PESQ 均有效时更新。
                else:
                    self.scheduler.step()

            if (self.rank == 0) and (epoch % self.save_checkpoint_interval == 0):
                self._save_checkpoint(epoch, score)

        if self.rank == 0:
            if self.state_dict_best is not None:
                torch.save(
                    self.state_dict_best,
                    os.path.join(
                        self.checkpoint_path,
                        "best_model_{}.tar".format(
                            str(self.state_dict_best["epoch"]).zfill(3)
                        ),
                    ),
                )
            else:
                print("[PESQ] 没有完整有效的验证轮次，未生成best_model检查点。")
            end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            config_path = os.path.join(self.exp_path, "config.yaml")
            cfg = OmegaConf.load(config_path)
            cfg["trainer"]["train_end_time"] = end_time
            OmegaConf.save(cfg, config_path)

            print(f"------------Training for {self.epochs} epochs is done!------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-C",
        "--config",
        default="JNF_SSF/configs/cfg_train_libri_g18.yaml",
    )
    parser.add_argument("-D", "--device", default="4,5,6,7")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    args.world_size = len(args.device.split(","))

    # g18 的 P2P/CUMEM 路径会卡在首次 barrier，按配置使用 SHM 通信。
    if config.get("DDP", {}).get("nccl_p2p_disable", False):
        os.environ["NCCL_P2P_DISABLE"] = "1"
    print(
        f"[Startup] config={args.config}, GPUs={args.device}, "
        f"world_size={args.world_size}, "
        f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE', 'unset')}",
        flush=True,
    )

    if args.world_size > 1:
        torch.multiprocessing.spawn(
            run,
            args=(
                config,
                args,
            ),
            nprocs=args.world_size,
            join=True,
        )
    else:
        run(0, config, args)
