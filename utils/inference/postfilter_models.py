"""从独立推理包加载四种 PASE 后处理模型，统一单路 16 kHz 波形接口。"""

import hashlib
import importlib
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

import numpy as np


_BUNDLES = {"unipase": "Omni_PASE_infer", "stupase": "StuPASE_infer"}
_VARIANTS = {
    "unipase_ft": ("unipase", "best_adapter.pt"),
    "unipase_official": ("unipase", "Adapter.pt"),
    "stupase_ft": ("stupase", "best_cfm.pt"),
    "stupase_official": ("stupase", "CFM.pt"),
}
_SAMPLE_RATE = 16000


def resolve_model_files(model_root, model_name):
    """校验模型代码和 16 kHz 推理所需权重，返回各构造参数对应的绝对路径。"""
    if model_name not in _VARIANTS:
        raise ValueError(f"未知后处理模型 {model_name!r}，可选值：{', '.join(_VARIANTS)}")
    family, checkpoint = _VARIANTS[model_name]
    bundle = Path(model_root).expanduser().resolve() / _BUNDLES[family]
    checkpoint_dir = bundle / "checkpoints"
    if family == "unipase":
        files = {
            "dewavlm_ckpt_path": checkpoint_dir / "DeWavLM-Omni.pt",
            "adapter_ckpt_path": checkpoint_dir / checkpoint,
            "vocoder_ckpt_path": checkpoint_dir / "Vocoder_DWO-L1.pt",
        }
    else:
        files = {
            "dewavlm_ckpt_path": checkpoint_dir / "DeWavLM-R.pt",
            "cfm_ckpt_path": checkpoint_dir / checkpoint,
            "vocoder_ckpt_path": checkpoint_dir / "Vocoder_Mel-16k.pt",
        }
    for path in (bundle / "models" / f"{family}.py", *files.values()):
        if not path.is_file():
            raise FileNotFoundError(f"后处理模型 {model_name} 缺少文件：{path}")
    return files


def _import_model(bundle, family):
    """通过独立命名空间加载模型包，避免多个 models 目录互相覆盖。"""
    token = hashlib.sha256(str(bundle).encode()).hexdigest()
    namespace = f"_core_dse_postfilter_{token}"
    if namespace not in sys.modules:
        spec = importlib.machinery.ModuleSpec(namespace, loader=None, is_package=True)
        spec.submodule_search_locations = [str(bundle)]
        sys.modules[namespace] = importlib.util.module_from_spec(spec)
    return importlib.import_module(f"{namespace}.models.{family}")


def load_postfilter(model_root, model_name, device, *, cpu_threads=4):
    """在指定设备加载后处理模型，返回接收 16 kHz 单声道数组的推理函数。"""
    files = resolve_model_files(model_root, model_name)
    family, _ = _VARIANTS[model_name]
    bundle = files["dewavlm_ckpt_path"].parents[1]

    import torch

    module = _import_model(bundle, family)
    device = torch.device(device)
    torch.set_num_threads(cpu_threads)
    if family == "unipase":
        # 沿用模型包 16 kHz 推理设置，高采样率才需要 PostNet。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = module.UniPASE(enable_postnet=False, **files).eval().to(device)
        options = {"sr_in": _SAMPLE_RATE, "sr_out": _SAMPLE_RATE, "enable_plc": True}
    else:
        # 沿用模型包默认的随机种子与流匹配采样设置。
        torch.manual_seed(0)
        model = module.StuPASE(**files).eval().to(device)
        options = {"sr": _SAMPLE_RATE, "steps": 8, "cfg_strength": 0.5, "sway_sampling_coef": -1.0}

    def enhance(waveform):
        """增强一条有限值波形并按输入峰值缩放，保持采样点数不变。"""
        waveform = np.ascontiguousarray(waveform, dtype=np.float32)
        if waveform.ndim != 1 or waveform.size < 640 or not np.isfinite(waveform).all():
            raise ValueError(f"{model_name} 需要至少 640 点的有限值单声道波形")
        with torch.inference_mode():
            inputs = torch.from_numpy(waveform).unsqueeze(0).to(device)
            estimate = model(inputs, **options)
        if tuple(estimate.shape) != (1, waveform.size):
            raise RuntimeError(f"{model_name} 输出形状异常：{tuple(estimate.shape)}")
        enhanced = estimate[0].detach().float().cpu().numpy()
        if not np.isfinite(enhanced).all():
            raise RuntimeError(f"{model_name} 输出波形含非有限值")
        # 模型包用归一化后的增强波形乘回原始输入峰值。
        enhanced = enhanced / (np.abs(enhanced).max() + 1e-8) * np.abs(waveform).max()
        return np.ascontiguousarray(enhanced, dtype=np.float32)

    return enhance
