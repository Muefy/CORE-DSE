# 功能：训练使用三维目标方向的 CORE-DSE 模型。
# 本次修改：模型导入路径更新为 models.SpatialNet_CORE.CORE。
import os  # 用于操作文件和目录
import torch  # PyTorch库，用于深度学习
import random  # 用于生成随机数和进行随机操作
import shutil  # 用于执行文件操作，如复制和删除
import argparse  # 用于解析命令行参数
import numpy as np  # 用于数值计算，支持矩阵等
from datetime import datetime  # 用于处理日期和时间
from pathlib import Path  # 用于操作路径
from omegaconf import OmegaConf  # 用于加载配置文件
from tqdm import tqdm  # 用于显示进度条
from glob import glob  # 用于查找符合特定规则的路径名
from pesq import PesqError, pesq  # 导入PESQ及其错误处理类型
from joblib import Parallel, delayed  # 用于并行处理
import soundfile as sf  # 用于读取和写入音频文件
import torch.distributed as dist  # 用于分布式训练
from torch.utils.tensorboard import SummaryWriter  # 用于TensorBoard可视化
from utils.distributed_utils import reduce_value  # 用于处理分布式训练时的梯度归约

from models.SpatialNet_CORE import CORE as Model

from utils.loss_factory import HybridLoss as Loss
from utils.dataloader_3D import LibriSpeechJoint3DDataset as Dataset
from utils.scheduler import LinearWarmupCosineAnnealingLR as WarmupLR

# 固定随机种子，确保训练可重复（43）
seed = 10
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# 可选：保证每次计算的结果相同，但可能会影响速度
# torch.backends.cudnn.deterministic = True


def run(rank, config, args):
    # 分布式训练设置，多个GPU时，初始化进程组
    if args.world_size > 1:
        os.environ["MASTER_ADDR"] = "localhost"  # 设置主节点地址
        os.environ["MASTER_PORT"] = "12352"  # 设置端口号
        torch.cuda.set_device(rank)  # 设置当前设备为rank对应的GPU
        process_device = torch.device("cuda", rank)
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=args.world_size,
            device_id=process_device,
        )
        dist.barrier(device_ids=[rank])  # 使用当前rank对应的GPU完成进程同步
        if rank == 0:
            print(f"[DDP] NCCL barrier passed: world_size={args.world_size}", flush=True)

    # 初始化设备参数
    args.rank = rank
    args.device = torch.device("cuda", rank)

    # 根据配置文件设置数据集
    collate_fn = Dataset.collate_fn if hasattr(Dataset, "collate_fn") else None
    shuffle = False if args.world_size > 1 else True  # 如果是分布式训练，禁用数据打乱

    # 训练集和数据加载器的初始化
    train_dataset = Dataset(**config["train_dataset"])  # 加载训练数据集
    train_sampler = (
        torch.utils.data.distributed.DistributedSampler(train_dataset)
        if args.world_size > 1
        else None
    )  # 分布式采样
    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        **config["train_dataloader"],
        shuffle=shuffle,
        collate_fn=collate_fn,
    )  # 创建训练数据加载器

    # 验证集和数据加载器的初始化
    validation_dataset = Dataset(**config["validation_dataset"])  # 加载验证数据集
    validation_sampler = (
        torch.utils.data.distributed.DistributedSampler(validation_dataset)
        if args.world_size > 1
        else None
    )  # 分布式采样
    validation_dataloader = torch.utils.data.DataLoader(
        dataset=validation_dataset,
        sampler=validation_sampler,
        **config["validation_dataloader"],
        shuffle=False,
        collate_fn=collate_fn,
    )  # 创建验证数据加载器

    # 初始化模型，使用配置中的网络结构参数
    if "network_config" in config:
        model = Model(**config["network_config"]).to(args.device)
    else:
        model = Model().to(args.device)

    # 如果是分布式训练，使用 DistributedDataParallel（DDP）包装模型
    if args.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    # 初始化优化器，使用Adam优化器
    optimizer = torch.optim.Adam(params=model.parameters(), **config["optimizer"])

    # 学习率调度器的初始化
    scheduler = WarmupLR(optimizer, **config["scheduler"]["kwargs"])

    # 损失函数的初始化
    loss_func = Loss(**config["loss"]).to(args.device)

    # 初始化Trainer类，传入所有相关参数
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

    # 开始训练，并确保异常退出时释放分布式资源
    try:
        trainer.train()
    finally:
        if args.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


class Trainer:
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
        # 初始化训练器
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

        # 加载训练配置参数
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

        # 设置训练起始epoch和最佳得分
        self.start_epoch = 1
        self.best_score = -float("inf")
        self.state_dict_best = None

        # 设置实验目录路径，用于保存模型和日志等
        if not self.resume:
            # 如果不是恢复训练，就新建一个实验目录
            self.exp_path = (
                self.trainer_config["exp_path"]
                + "_"
                + datetime.now().strftime("%Y-%m-%d-%Hh%Mm")
            )
        else:
            self.exp_path = self.trainer_config["resume_path"]
            # # 如果是恢复训练，就查找上次的实验目录
            # latest_path = self.get_latest_exp_path(self.trainer_config["exp_path"])
            # if latest_path is None:
            #     raise ValueError("不存在上次实验目录，无法恢复训练，请检查！")
            # self.exp_path = latest_path

        # 在实验目录下创建日志/检查点/样本/代码文件夹
        self.log_path = os.path.join(self.exp_path, "logs")
        self.checkpoint_path = os.path.join(self.exp_path, "checkpoints")
        # self.sample_path = os.path.join(self.exp_path, "val_samples")
        self.code_path = os.path.join(self.exp_path, "codes")
        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.checkpoint_path, exist_ok=True)
        # os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.code_path, exist_ok=True)

        if self.rank == 0:
            # 保存配置文件和代码
            data = OmegaConf.create(config)
            OmegaConf.save(data, os.path.join(self.exp_path, "config.yaml"))
            shutil.copy2(__file__, os.path.join(self.code_path, "train.py"))
            shutil.copytree(
                Path(__file__).parent / "models",
                Path(self.code_path) / "models",
                dirs_exist_ok=True,
            )
            # 在log_path下保存日志文件
            self.writer = SummaryWriter(self.log_path)
            # 在 exp_path 下生成 README.md 文件
            if self.resume is False:
                info_path = os.path.join(self.exp_path, "README.md")
                exp_info = self.config["exp_info"]
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write("# 实验说明：\n\n")
                    f.write(str(exp_info))
                    f.write("\n")

        # 如果恢复训练，加载保存的检查点
        if self.resume:
            self._resume_checkpoint()
        else:
            # 记录训练开始时间
            if self.rank == 0:
                self.config["trainer"]["train_start_time"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                OmegaConf.save(self.config, os.path.join(self.exp_path, "config.yaml"))

    def get_latest_exp_path(self, base_path):
        """获取最新的实验目录路径"""
        # 获取父目录
        parent_dir = os.path.dirname(base_path)
        base_name = os.path.basename(base_path)

        if not os.path.exists(parent_dir):
            return None

        # 在父目录下查找所有以基础目录名开头的目录
        exp_dirs = [
            d
            for d in os.listdir(parent_dir)
            if os.path.isdir(os.path.join(parent_dir, d)) and d.startswith(base_name)
        ]

        if not exp_dirs:
            return None

        # 按时间戳排序，返回最新的目录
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

        # 保存检查点
        torch.save(
            state_dict,
            os.path.join(self.checkpoint_path, f"model_{str(epoch).zfill(3)}.tar"),
        )

        # 如果当前模型得分更好，保存最佳模型
        if score is not None and score > self.best_score:
            # 用当前检查点的模型状态更新最佳模型状态
            self.state_dict_best = state_dict.copy()
            self.best_score = score

    def _resume_checkpoint(self):
        """恢复训练时，加载最新的检查点"""
        # 获取最新的检查点文件
        latest_checkpoints = sorted(
            glob(os.path.join(self.checkpoint_path, "model_*.tar"))
        )[-1]

        # 加载最新的检查点
        checkpoint = torch.load(latest_checkpoints, map_location=self.device)

        # 加载检查点中的epoch、优化器、学习率调度器和模型状态
        self.start_epoch = checkpoint["epoch"] + 1  # 从下一个epoch开始训练
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.world_size > 1:  # 如果是分布式训练，加载模型状态到DDP模型中
            self.model.module.load_state_dict(checkpoint["model"])
        else:
            self.model.load_state_dict(checkpoint["model"])

    def _train_epoch(self, epoch):
        """训练一个epoch"""
        total_loss = 0

        # 如果数据集有sample_data_per_epoch方法，调用它来采样数据
        if hasattr(self.train_dataloader.dataset, "sample_data_per_epoch"):
            self.train_dataloader.dataset.sample_data_per_epoch()

        # 初始化训练进度条
        self.train_bar = tqdm(self.train_dataloader, ncols=110)

        # 遍历训练数据（step是当前epoch中已处理的batch数量）
        for step, (noisy, clean, target_dir) in enumerate(self.train_bar, 1):
            noisy = noisy.to(self.device)
            clean = clean.to(self.device)
            target_dir = target_dir.to(self.device)

            # 前向传播，获取增强后的语音
            enhanced = self.model(noisy, target_dir)

            # 如果输出是多通道，取第一个通道
            if len(enhanced.shape) > 2:
                enhanced = enhanced[:, 0, :]

            # 计算损失
            loss = self.loss_func(enhanced, clean)
            if self.world_size > 1:
                loss = reduce_value(loss)  # 如果是分布式训练，归约损失
            total_loss += loss.item()

            # 更新进度条描述
            self.train_bar.desc = "   train[{}/{}][{}]".format(
                epoch,
                self.epochs,
                datetime.now().strftime("%Y-%m-%d-%H:%M"),
            )
            self.train_bar.postfix = "train_loss={:.3f}".format(total_loss / step)

            # 反向传播，更新模型参数
            self.optimizer.zero_grad()  # 梯度清零
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.clip_grad_norm_value
            )  # 梯度裁剪
            self.optimizer.step()  # 更新优化器

            # 如果学习率调度是按step更新
            if self.config["scheduler"]["update_interval"] == "step":
                self.scheduler.step()  # 更新学习率调度器

        # 如果是分布式训练，确保所有设备同步
        if self.world_size > 1 and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        # TensorBoard记录训练信息
        if self.rank == 0:
            self.writer.add_scalars(
                "lr", {"lr": self.optimizer.param_groups[0]["lr"]}, epoch
            )
            self.writer.add_scalars(
                "train_loss", {"train_loss": total_loss / step}, epoch
            )

    @torch.inference_mode()  # 验证过程中禁用梯度计算
    def _validation_epoch(self, epoch):
        """验证一个epoch"""
        total_loss = 0
        total_pesq_score = 0.0
        total_pesq_count = 0
        total_pesq_failed = 0

        # 初始化验证进度条
        self.validation_bar = tqdm(self.validation_dataloader, ncols=123)
        for step, (noisy, clean, target_dir) in enumerate(self.validation_bar, 1):
            noisy = noisy.to(self.device)
            clean = clean.to(self.device)
            target_dir = target_dir.to(self.device)

            # 前向传播，获取增强后的语音
            enhanced = self.model(noisy, target_dir)

            # 如果输出是多通道，取第一个通道
            if len(enhanced.shape) > 2:
                enhanced = enhanced[:, 0, :]

            # 计算损失
            loss = self.loss_func(enhanced, clean)
            if self.world_size > 1:
                loss = reduce_value(loss)  # 如果是分布式训练，归约损失
            total_loss += loss.item()

            # 计算PESQ分数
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
            )  # PESQ错误返回负错误码，不抛出异常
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

            # # 每10个epoch保存一次样本（只保存前三条样本）
            # if self.rank == 0 and (epoch == 1 or epoch % 10 == 0) and step <= 3:
            #     noisy_path = os.path.join(
            #         self.sample_path, "sample_{}_noisy.wav".format(step)
            #     )
            #     clean_path = os.path.join(
            #         self.sample_path, "sample_{}_clean.wav".format(step)
            #     )
            #     enhanced_path = os.path.join(
            #         self.sample_path,
            #         "sample_{}_enh_epoch{}.wav".format(step, str(epoch).zfill(3)),
            #     )
            #     if not os.path.exists(noisy_path):
            #         noisy = noisy.cpu().numpy()
            #         sf.write(noisy_path, noisy[0], samplerate=self.config["Data"]["fs"])
            #         sf.write(clean_path, clean[0], samplerate=self.config["Data"]["fs"])
            #     sf.write(enhanced_path, enhanced[0], samplerate=self.config["Data"]["fs"])

            # 更新验证进度条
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

        # 如果是分布式训练，确保所有设备同步
        if (self.world_size > 1) and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        # 汇总所有进程的PESQ分数、样本数和失败数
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

        # TensorBoard记录验证信息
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
            self._resume_checkpoint()  # 如果是恢复训练，加载检查点

        for epoch in range(self.start_epoch, self.epochs + 1):
            # 分布式训练下同步数据
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            # 训练一个epoch
            self._set_train_mode()
            self._train_epoch(epoch)

            # 验证一个epoch
            self._set_eval_mode()
            valid_loss, score = self._validation_epoch(epoch)

            # 如果学习率调度器是按epoch更新
            if self.config["scheduler"]["update_interval"] == "epoch":
                if self.config["scheduler"]["use_plateau"]:
                    if score is not None:
                        self.scheduler.step(score)  # 仅使用完整有效的PESQ更新
                else:
                    self.scheduler.step()  # 常规更新

            # 每隔save_checkpoint_interval个epoch保存一次模型检查点
            if (self.rank == 0) and (epoch % self.save_checkpoint_interval == 0):
                self._save_checkpoint(epoch, score)

        if self.rank == 0:
            # 保存最佳模型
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
            # 记录训练结束时间
            end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            config_path = os.path.join(self.exp_path, "config.yaml")
            cfg = OmegaConf.load(config_path)
            cfg["trainer"]["train_end_time"] = end_time
            OmegaConf.save(cfg, config_path)

            print(f"------------Training for {self.epochs} epochs is done!------------")


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser()  # 创建解析器
    parser.add_argument(
        "-C",
        "--config",
        default="JNF_SSF/configs/cfg_train_libri_g18.yaml",
    )
    parser.add_argument("-D", "--device", default="4,5,6,7")
    args = parser.parse_args()  # args为Namespace对象，可以理解为通过"."访问的字典

    # 加载配置文件
    config = OmegaConf.load(args.config)

    # 设置可用的GPU和进程数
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

    # 如果是分布式训练，使用多进程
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
    # 单进程训练
    else:
        run(0, config, args)
