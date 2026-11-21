"""下载固定版本的两个 ASR 资源，生成可校验清单并独立保存英语规范化词表。"""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.evaluation.asr_config import ASR_MODEL_SPECS, NORMALIZER_SHA256


args = {
    "resource_root": PROJECT_ROOT / "utils/evaluation/pretrained",  # 共享评估资源根目录。
    "models": ["whisper", "qwen"],  # 需要准备的固定版本模型。
    "max_workers": 4,  # 下载文件并行数。
}


def _sha256(path):
    """分块计算资源 SHA256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(resource_root=None, models=None, max_workers=4):
    """从官方固定 revision 准备资源，输出完整清单及其固定哈希。"""
    from huggingface_hub import snapshot_download

    root = Path(args["resource_root"] if resource_root is None else resource_root).resolve() / "asr"
    selected = args["models"] if models is None else models
    if not selected or any(name not in ASR_MODEL_SPECS for name in selected) or len(set(selected)) != len(selected):
        raise ValueError("models 必须是 whisper、qwen 组成的非空无重复列表")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"schema": 1, "models": {}}
    for name in selected:
        spec = ASR_MODEL_SPECS[name]
        directory = root / spec["directory"]
        snapshot_download(
            spec["model"], revision=spec["revision"], local_dir=directory, max_workers=max_workers,
            allow_patterns=["*.json", "*.txt", "*.safetensors"],
        )
        files = sorted(path for path in directory.rglob("*") if path.is_file()
                       and not any(part.startswith(".") for part in path.relative_to(directory).parts)
                       and path.name != "manifest.json")
        declared = {**spec, "sha256": {path.relative_to(directory).as_posix(): _sha256(path) for path in files}}
        encoded = json.dumps(declared, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        (directory / "manifest.json").write_text(encoded, encoding="utf-8")
        checksum = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        manifest["models"][name] = {"directory": spec["directory"], "manifest_sha256": checksum}
        print(f"ASR 资源已准备：{name} revision={spec['revision']}", flush=True)
        print(f"ASR_MANIFEST_SHA256[{name!r}]={checksum}", flush=True)
    normalizer = root / "normalizer.json"
    if not normalizer.is_file():
        source = root.parent / "wer/normalizer.json"
        if source.is_file():
            normalizer.write_bytes(source.read_bytes())
        else:
            from huggingface_hub import hf_hub_download
            source = hf_hub_download("openai/whisper-large-v3", "normalizer.json",
                                     revision="06f233fe06e710322aca913c1bc4249a0d71fce1")
            normalizer.write_bytes(Path(source).read_bytes())
    if _sha256(normalizer) != NORMALIZER_SHA256:
        raise ValueError("英语规范化词表 SHA256 不符")
    manifest["normalizer"] = {"file": normalizer.name, "sha256": NORMALIZER_SHA256}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(encoded, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    main(**args)
