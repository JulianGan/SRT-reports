"""
这个脚本负责检查环境、复制并改写官方 YAML 配置、记录运行 manifest，
最后用 os.execv 跳转到官方训练脚本执行 PPS/STLoRA 训练。
"""
#!/usr/bin/env python3
"""
注意这个脚本里的路径是对我的modelscope NoteBook的路径进行的硬编码，
在自己的计算机上跑的时候需要进行修改。
Prepare and launch the official SliderEdit STLoRA PPS training workflow.

This wrapper deliberately does not reimplement or refactor the author's
training algorithm. It:
1. Copies the official PPS YAML configuration.
2. Rewrites only local paths and run-control fields.
3. Records an auditable run manifest.
4. Replaces itself with the official training entry point.

Recommended sequence:
    # Small end-to-end PPS smoke test
    python 02_train_pps_repro.py --mode smoke

    # Full training with the same training hyperparameters as the official
    # config, but reduced validation overhead
    python 02_train_pps_repro.py --mode full --profile efficient

    # Strict public-GitHub configuration
    python 02_train_pps_repro.py --mode full --profile official

Resume an interrupted full run:
    python 02_train_pps_repro.py \
        --mode full --profile efficient --resume auto
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Set runtime policy before importing torch or Transformers-related packages.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("OTEL_METRICS_EXPORTER", "none")
os.environ.setdefault("OTEL_TRACES_EXPORTER", "none")
os.environ.pop("TRANSFORMERS_CACHE", None)

import torch
from omegaconf import OmegaConf


ROOT = Path("/mnt/workspace/slideredit_repro")
PROJECT_ROOT = ROOT / "src" / "SliderEdit"
OFFICIAL_TRAIN_SCRIPT = (
    PROJECT_ROOT / "training" / "train_stlora_flux_kontext.py"
)
OFFICIAL_CONFIG = (
    PROJECT_ROOT
    / "training"
    / "configs"
    / "train_stlora_pps_flux_kontext.yaml"
)
LOCAL_MODEL = ROOT / "models" / "FLUX.1-Kontext-dev"
LOCAL_DATASET = ROOT / "datasets" / "slideredit_faces_dataset"
EXPERIMENT_ROOT = ROOT / "experiments" / "pps_repro"

SMOKE_PROMPTS = [
    "make the person laugh",
    "make the hair curly",
    "make the hair blonde",
    "make the person fat",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch an auditable reproduction of SliderEdit PPS training."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="Run a short end-to-end test or the complete training schedule.",
    )
    parser.add_argument(
        "--profile",
        choices=("official", "efficient"),
        default="efficient",
        help=(
            "official: exact public YAML validation schedule; "
            "efficient: identical training updates with less validation overhead."
        ),
    )
    parser.add_argument(
        "--resume",
        choices=("auto", "never", "force"),
        default="auto",
        help=(
            "auto resumes if checkpoints exist; never starts fresh; "
            "force requires an existing checkpoint."
        ),
    )
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=None,
        help="Optional explicit override for debugging or ablation.",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=None,
        help="Optional batch-size override.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write and print the generated config without starting training.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_checkpoint(output_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    if not output_dir.exists():
        return None

    for path in output_dir.iterdir():
        if not path.is_dir() or not path.name.startswith("checkpoint-"):
            continue
        try:
            step = int(path.name.split("-", 1)[1])
        except ValueError:
            continue
        candidates.append((step, path))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def require_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files/directories:\n" + "\n".join(missing)
        )


def configure_run(args: argparse.Namespace) -> tuple[Any, Path, Path]:
    config = OmegaConf.load(OFFICIAL_CONFIG)

    if args.mode == "smoke":
        run_name = "smoke"
        output_dir = EXPERIMENT_ROOT / run_name / "checkpoints"
        config.wandb_run_name = "stlora_pps_smoke"
        config.max_train_steps = 2
        config.train_batch_size = 1
        config.gradient_accumulation_steps = 1
        config.checkpointing_steps = 1

        # Keep one minimal validation image so the official validation path is
        # tested without generating the original 75-image grid.
        config.validation_steps = 2
        config.validation_prompts = [
            ["make the hair curly", "make the person laugh"]
        ]
        config.validation_images = [
            str(LOCAL_DATASET / "woman_7.png")
        ]
        config.validation_lora_scales = [0.0]

        config.training_single_edit_prompts = SMOKE_PROMPTS
        config.max_num_instructions_per_prompt = 2

    elif args.profile == "official":
        run_name = "full_official"
        output_dir = EXPERIMENT_ROOT / run_name / "checkpoints"
        config.wandb_run_name = "stlora_pps_full_official"
        # All public YAML hyperparameters and validation settings remain intact.

    else:
        run_name = "full_efficient"
        output_dir = EXPERIMENT_ROOT / run_name / "checkpoints"
        config.wandb_run_name = "stlora_pps_full_efficient"

        # Training data, rank, optimizer settings, LR, batch size and the
        # 2000 update steps remain identical to the public config. Only
        # validation frequency/grid size is reduced to avoid repeated
        # generation dominating GPU time.
        config.validation_steps = 500
        config.validation_lora_scales = [-1.0, 0.0, 1.0]

    if args.max_train_steps is not None:
        if args.max_train_steps <= 0:
            raise ValueError("--max-train-steps must be positive.")
        config.max_train_steps = args.max_train_steps

    if args.train_batch_size is not None:
        if args.train_batch_size <= 0:
            raise ValueError("--train-batch-size must be positive.")
        config.train_batch_size = args.train_batch_size

    config.pretrained_model_name_or_path = str(LOCAL_MODEL)
    config.images_dataset_path = str(LOCAL_DATASET)
    config.output_dir = str(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    config_dir = EXPERIMENT_ROOT / run_name / "config"
    logs_dir = EXPERIMENT_ROOT / run_name / "logs"
    config_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = latest_checkpoint(output_dir)

    if args.mode == "smoke":
        # A smoke run should be deterministic and short. Existing smoke output
        # is not silently resumed.
        config.resume_from_checkpoint = False
    elif args.resume == "never":
        config.resume_from_checkpoint = False
    elif args.resume == "force":
        if checkpoint is None:
            raise RuntimeError(
                f"--resume force was requested, but no checkpoint exists in "
                f"{output_dir}"
            )
        config.resume_from_checkpoint = True
    else:
        config.resume_from_checkpoint = checkpoint is not None

    config_path = config_dir / "generated_config.yaml"
    OmegaConf.save(config=config, f=str(config_path))

    return config, config_path, logs_dir


def write_manifest(
    args: argparse.Namespace,
    config: Any,
    config_path: Path,
    logs_dir: Path,
) -> Path:
    checkpoint = latest_checkpoint(Path(config.output_dir))

    manifest = {
        "created_at": datetime.now().isoformat(),
        "mode": args.mode,
        "profile": args.profile,
        "python_executable": sys.executable,
        "python_version": sys.version.replace("\n", " "),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "gpu_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_total_vram_gib": (
            torch.cuda.get_device_properties(0).total_memory / 1024**3
            if torch.cuda.is_available()
            else None
        ),
        "official_train_script": str(OFFICIAL_TRAIN_SCRIPT),
        "official_train_script_sha256": sha256(OFFICIAL_TRAIN_SCRIPT),
        "official_config": str(OFFICIAL_CONFIG),
        "official_config_sha256": sha256(OFFICIAL_CONFIG),
        "generated_config": str(config_path),
        "generated_config_sha256": sha256(config_path),
        "model_path": str(LOCAL_MODEL),
        "dataset_path": str(LOCAL_DATASET),
        "output_dir": str(config.output_dir),
        "resume_from_checkpoint": bool(config.resume_from_checkpoint),
        "latest_checkpoint_before_launch": (
            str(checkpoint) if checkpoint is not None else None
        ),
        "key_hyperparameters": {
            "max_train_steps": int(config.max_train_steps),
            "learning_rate": float(config.learning_rate),
            "train_batch_size": int(config.train_batch_size),
            "gradient_accumulation_steps": int(
                config.gradient_accumulation_steps
            ),
            "lora_rank": int(config.lora_rank),
            "lora_dropout": float(config.lora_dropout),
            "max_num_instructions_per_prompt": int(
                config.max_num_instructions_per_prompt
            ),
            "checkpointing_steps": int(config.checkpointing_steps),
            "validation_steps": int(config.validation_steps),
            "validation_lora_scales": list(config.validation_lora_scales),
        },
    }

    manifest_path = logs_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest_path


def main() -> None:
    args = parse_args()

    require_paths(
        [
            OFFICIAL_TRAIN_SCRIPT,
            OFFICIAL_CONFIG,
            LOCAL_MODEL / "model_index.json",
            LOCAL_DATASET,
            LOCAL_DATASET / "woman_7.png",
        ]
    )

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is unavailable.")
    if torch.version.hip is None:
        raise RuntimeError("The active PyTorch build is not a ROCm build.")

    config, config_path, logs_dir = configure_run(args)
    manifest_path = write_manifest(args, config, config_path, logs_dir)

    print("========== PPS REPRODUCTION LAUNCH ==========")
    print("mode:", args.mode)
    print("profile:", args.profile)
    print("torch:", torch.__version__)
    print("hip:", torch.version.hip)
    print("official_train_script:", OFFICIAL_TRAIN_SCRIPT)
    print("generated_config:", config_path)
    print("manifest:", manifest_path)
    print("output_dir:", config.output_dir)
    print("resume_from_checkpoint:", config.resume_from_checkpoint)
    print("max_train_steps:", config.max_train_steps)
    print("train_batch_size:", config.train_batch_size)
    print("validation_steps:", config.validation_steps)
    print("validation_lora_scales:", list(config.validation_lora_scales))

    print("\n========== GENERATED CONFIG ==========")
    print(OmegaConf.to_yaml(config, resolve=True))

    if args.dry_run:
        print("PPS_REPRO_DRY_RUN=PASS")
        return

    os.chdir(PROJECT_ROOT)
    os.environ["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        + os.pathsep
        + os.environ.get("PYTHONPATH", "")
    )

    print("PPS_REPRO_EXEC_OFFICIAL_TRAINING=YES", flush=True)

    # Replace the wrapper process with the official entry point. The base
    # model is therefore loaded only once in the actual training process.
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(OFFICIAL_TRAIN_SCRIPT),
            "--config",
            str(config_path),
        ],
    )


if __name__ == "__main__":
    main()
