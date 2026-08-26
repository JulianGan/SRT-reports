"""Run the controlled NEO two-image position-bias evaluation on a reviewed local snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.jsonl"
MODEL_REVISION = "d79335f840b73e31206794342b60566bf5dcfad2"
PROMPT = (
    "Compare only the two symbols inside the black boxes. "
    "Are they the same symbol design? Answer only A or B. "
    "A = same. B = different."
)
PATCH_SIZE = 16
EXPECTED_SIZE = (512, 512)
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all manifest rows")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_answer(text: str) -> str | None:
    match = re.fullmatch(r"\s*([AB])\s*[.!]?\s*", text or "", flags=re.I)
    return match.group(1).upper() if match else None


def load_image_native(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    image = Image.open(path).convert("RGB")
    if image.size != EXPECTED_SIZE:
        raise ValueError(f"unexpected image size for {path}: {image.size}, expected {EXPECTED_SIZE}")

    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD

    channels, height, width = tensor.shape
    grid_h, grid_w = height // PATCH_SIZE, width // PATCH_SIZE
    patches = (
        tensor.view(channels, grid_h, PATCH_SIZE, grid_w, PATCH_SIZE)
        .permute(1, 3, 0, 2, 4)
        .reshape(grid_h * grid_w, channels * PATCH_SIZE**2)
    )
    grid_hw = torch.tensor([[grid_h, grid_w]], dtype=torch.long)
    return patches, grid_hw


def load_rows(limit: int) -> list[dict]:
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit < 0:
        raise ValueError("--limit must be non-negative")
    return rows[:limit] if limit else rows


def successful_keys(output: Path) -> set[tuple[str, str]]:
    if not output.exists():
        return set()
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        (row["template_id"], row["condition"])
        for row in rows
        if not row.get("error")
    }


def main() -> None:
    args = parse_args()
    model_dir = args.model_dir.expanduser().resolve()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise SystemExit("BLOCKED: CUDA is unavailable")
    free, _ = torch.cuda.mem_get_info(0)
    if free < 12 * 1024**3:
        raise SystemExit(f"BLOCKED: only {free / 1024**3:.2f} GiB free on logical GPU 0")
    if not model_dir.is_dir():
        raise SystemExit(f"BLOCKED: model directory does not exist: {model_dir}")
    if not (model_dir / "model.safetensors.index.json").is_file():
        raise SystemExit(f"BLOCKED: incomplete model snapshot: {model_dir}")

    if args.overwrite:
        output.unlink(missing_ok=True)
    done = successful_keys(output)
    rows = load_rows(args.limit)

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    print(f"Loading reviewed local model snapshot: {model_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True,
        use_fast=False,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        local_files_only=True,
    ).eval()
    device = next(model.parameters()).device
    generation_config = {
        "do_sample": False,
        "max_new_tokens": 8,
        "num_beams": 1,
    }

    recorded = 0
    for index, row in enumerate(rows):
        key = (row["template_id"], row["condition"])
        if key in done:
            print(f"SKIP {index + 1}/{len(rows)} {key}: already successful", flush=True)
            continue

        started = time.perf_counter()
        error = None
        raw_output = ""
        parsed = None
        peak_memory_gib = None
        try:
            left = ROOT / row["image_left"]
            right = ROOT / row["image_right"]
            if sha256(left) != row["sha256_left"] or sha256(right) != row["sha256_right"]:
                raise ValueError("image SHA-256 does not match manifest")

            left_pixels, left_grid = load_image_native(left)
            right_pixels, right_grid = load_image_native(right)
            pixel_values = torch.cat((left_pixels, right_pixels), dim=0).to(device=device, dtype=torch.bfloat16)
            grid_hw = torch.cat((left_grid, right_grid), dim=0).to(device=device)
            question = f"Image-1: <image>\nImage-2: <image>\n{PROMPT}"

            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                raw_output = model.chat(
                    tokenizer,
                    pixel_values=pixel_values,
                    grid_hw=grid_hw,
                    question=question,
                    generation_config=generation_config.copy(),
                )
            parsed = parse_answer(raw_output)
            peak_memory_gib = torch.cuda.max_memory_allocated() / 1024**3
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        result = {
            "sample_index": index,
            "template_id": row["template_id"],
            "condition": row["condition"],
            "correct_answer": row["correct_answer"],
            "image_left": row["image_left"],
            "image_right": row["image_right"],
            "raw_output": raw_output,
            "parsed_answer": parsed,
            "is_correct": parsed == row["correct_answer"] if parsed else False,
            "latency_seconds": round(time.perf_counter() - started, 4),
            "peak_memory_gib": round(peak_memory_gib, 4) if peak_memory_gib is not None else None,
            "error": error,
            "model_revision": MODEL_REVISION,
            "torch_version": torch.__version__,
        }
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
        recorded += 1
        print(
            f"DONE {index + 1}/{len(rows)} {key}: raw={raw_output!r}, parsed={parsed}, error={error}",
            flush=True,
        )

    print(f"Finished. Newly recorded: {recorded}. Output: {output}", flush=True)


if __name__ == "__main__":
    main()
