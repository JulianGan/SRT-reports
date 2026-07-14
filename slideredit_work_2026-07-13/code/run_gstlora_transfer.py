"""
这个脚本做的是一套完整的 GSTLoRA alpha sweep 推理实验。
注意，这个脚本里也是我的modelscope NoteBook的路径，自己运行需要修改。
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("OTEL_METRICS_EXPORTER", "none")
os.environ.setdefault("OTEL_TRACES_EXPORTER", "none")
os.environ.setdefault("OTEL_LOGS_EXPORTER", "none")
os.environ.pop("TRANSFORMERS_CACHE", None)

import torch
from PIL import Image, ImageDraw
from slideredit.pipelines import SliderEditFluxKontextPipeline

ROOT = Path("/mnt/workspace/slideredit_repro")
MODEL = ROOT / "models" / "FLUX.1-Kontext-dev"
GST = ROOT / "models" / "slideredit_official" / "example_training_gstlora_iter500.safetensors"
BASE_EXP = ROOT / "experiments" / "gstlora_transfer"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--exp-name", type=str, required=True)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance-scale", type=float, default=3.5)
    p.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[1.0, 0.5, 0.0, -0.5, -1.0],
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()

def gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)

def alpha_slug(alpha):
    sign = "pos" if alpha >= 0 else "neg"
    val = f"{abs(alpha):.2f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"{sign}_{val}"

def load_gstlora_compat(pipe, checkpoint):
    sig = inspect.signature(pipe.load_gstlora)
    kwargs = {}
    if "lora_rank" in sig.parameters:
        kwargs["lora_rank"] = 16
    if "lora_dropout" in sig.parameters:
        kwargs["lora_dropout"] = 0.0
    pipe.load_gstlora(str(checkpoint), **kwargs)

def make_sheet(items, path, title):
    cols = 3
    box = 320
    cell_w = 360
    label_h = 44
    margin = 16
    header = 64
    rows = (len(items) + cols - 1) // cols

    canvas = Image.new(
        "RGB",
        (
            margin + cols * (cell_w + margin),
            header + margin + rows * (box + label_h + margin),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), title, fill="black")

    for i, (label, image) in enumerate(items):
        row, col = divmod(i, cols)
        x = margin + col * (cell_w + margin)
        y = header + margin + row * (box + label_h + margin)

        thumb = image.copy()
        thumb.thumbnail((box, box), Image.Resampling.LANCZOS)

        bg = Image.new("RGB", (box, box), "white")
        bg.paste(thumb, ((box - thumb.width) // 2, (box - thumb.height) // 2))

        draw.text((x, y + 8), label, fill="black")
        canvas.paste(bg, (x, y + label_h))

    canvas.save(path)

def main():
    args = parse_args()

    exp_dir = BASE_EXP / args.exp_name
    outputs = exp_dir / "outputs"
    comparisons = exp_dir / "comparisons"
    metrics_dir = exp_dir / "metrics"

    for d in (outputs, comparisons, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    missing = [str(p) for p in [MODEL / "model_index.json", GST, args.image] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing:\n" + "\n".join(missing))

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("ROCm GPU unavailable")

    source = Image.open(args.image).convert("RGB")

    metrics = {
        "status": "running",
        "start_time": datetime.now().isoformat(),
        "image": str(args.image),
        "prompt": args.prompt,
        "alphas": args.alphas,
        "steps": args.steps,
        "seed": args.seed,
        "guidance_scale": args.guidance_scale,
        "checkpoint": str(GST),
        "runs": [],
    }

    status_path = metrics_dir / "status.json"
    metrics_path = metrics_dir / "metrics.json"
    pipe = None

    try:
        torch.cuda.empty_cache()

        print("========== GSTLORA TRANSFER EXPERIMENT ==========", flush=True)
        print("exp_name:", args.exp_name, flush=True)
        print("image:", args.image, flush=True)
        print("prompt:", args.prompt, flush=True)
        print("alphas:", args.alphas, flush=True)

        print("========== LOAD PIPELINE ==========", flush=True)
        t0 = time.perf_counter()
        pipe = SliderEditFluxKontextPipeline.from_pretrained(
            str(MODEL),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
            low_cpu_mem_usage=True,
        )
        print("cpu_load_seconds:", round(time.perf_counter() - t0, 3), flush=True)

        print("========== MOVE TO ROCM GPU ONCE ==========", flush=True)
        t0 = time.perf_counter()
        pipe = pipe.to("cuda")
        torch.cuda.synchronize()
        print("gpu_move_seconds:", round(time.perf_counter() - t0, 3), flush=True)

        common = dict(
            image=source,
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
        )

        print("========== BASE MODEL CONTROL ==========", flush=True)
        base_path = outputs / "base_model.png"
        if base_path.exists() and not args.overwrite:
            base = Image.open(base_path).convert("RGB")
        else:
            with torch.inference_mode():
                base = pipe(**common, generator=gen(args.seed)).images[0]
            torch.cuda.synchronize()
            base.save(base_path)
        print("BASE_MODEL_INFERENCE=PASS", flush=True)

        print("========== LOAD OFFICIAL GSTLORA ==========", flush=True)
        load_gstlora_compat(pipe, GST)
        print("GSTLORA_LOAD=PASS", flush=True)

        results = []

        print("========== ALPHA SWEEP ==========", flush=True)
        for alpha in args.alphas:
            out_path = outputs / f"alpha_{alpha_slug(alpha)}.png"

            if out_path.exists() and not args.overwrite:
                image = Image.open(out_path).convert("RGB")
                elapsed = None
            else:
                t0 = time.perf_counter()
                with torch.inference_mode():
                    image = pipe(
                        **common,
                        generator=gen(args.seed),
                        slider_alpha=alpha,
                    ).images[0]
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                image.save(out_path)

            results.append((alpha, image))
            metrics["runs"].append(
                {
                    "alpha": alpha,
                    "elapsed_seconds": elapsed,
                    "output": str(out_path),
                }
            )
            status_path.write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"alpha={alpha:g}: {out_path}", flush=True)

        items = [("Input", source), ("Base model", base)]
        items.extend((f"GSTLoRA alpha={a:g}", img) for a, img in results)

        comparison_path = comparisons / f"{args.exp_name}_comparison.png"
        make_sheet(items, comparison_path, f'Prompt: "{args.prompt}"')

        metrics["status"] = "pass"
        metrics["end_time"] = datetime.now().isoformat()
        metrics["comparison"] = str(comparison_path)

        metrics_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        status_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("comparison:", comparison_path, flush=True)
        print("GSTLORA_TRANSFER=PASS", flush=True)

    except Exception as exc:
        metrics["status"] = "failed"
        metrics["error_type"] = type(exc).__name__
        metrics["error"] = str(exc)
        metrics["traceback"] = traceback.format_exc()

        status_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("GSTLORA_TRANSFER=FAILED", flush=True)
        traceback.print_exc()
        raise

    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(
            "allocated_after_cleanup_gib:",
            round(torch.cuda.memory_allocated() / 1024**3, 3),
            flush=True,
        )
        print("GSTLORA_TRANSFER_CLEANUP=PASS", flush=True)

if __name__ == "__main__":
    main()
