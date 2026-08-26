import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "Qwen3-VL-4B-Instruct"
RESULT_DIR = PROJECT_ROOT / "results" / "single_tests"


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用Qwen3-VL测试单张图片"
    )

    parser.add_argument(
        "--id",
        default=None,
        help="样本编号，例如scene_01",
    )

    parser.add_argument(
        "--image",
        default=None,
        help="图片路径，例如images/test_01.png",
    )

    parser.add_argument(
        "--question",
        default=None,
        help="向模型提出的问题",
    )

    parser.add_argument(
        "--reference",
        default=None,
        help="可选的标准答案",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="最多生成多少个token，默认128",
    )

    return parser.parse_args()


def calculate_sha256(path: Path):
    """计算图片摘要，用于确认图片是否被替换。"""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    args = parse_args()
    if args.id is None:
        args.id = input(
            "请输入样本ID，例如test_01："
        ).strip()

    if args.image is None:
        args.image = input(
            "请输入图片路径，例如images/test_01.png："
        ).strip()

    if args.question is None:
        args.question = input(
            "请输入要向模型提出的问题："
        ).strip()

    if args.reference is None:
        reference_input = input(
            "请输入标准答案；没有标准答案可直接回车："
        ).strip()

        if reference_input:
            args.reference = reference_input

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.id):
        raise ValueError(
            "样本ID只能包含英文字母、数字、下划线和连字符。"
        )

    image_path = Path(args.image)

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    image_path = image_path.resolve()

    if not image_path.exists():
        raise FileNotFoundError(
            f"图片不存在：{image_path}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"模型目录不存在：{MODEL_PATH}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到CUDA GPU。")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Qwen3-VL 单张图片测试")
    print("=" * 60)
    print(f"样本ID：{args.id}")
    print(f"图片：{image_path}")
    print(f"问题：{args.question}")
    print(f"标准答案：{args.reference}")
    print(f"GPU：{torch.cuda.get_device_name(0)}")
    print()

    print("[1/3] 加载Processor……")
    processor = AutoProcessor.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    print("[2/3] 加载模型……")
    load_start = time.perf_counter()

    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()

    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_start

    model_memory_gib = (
        torch.cuda.memory_allocated(0) / 1024 ** 3
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "url": str(image_path),
                },
                {
                    "type": "text",
                    "text": args.question,
                },
            ],
        }
    ]

    preprocess_start = time.perf_counter()

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = inputs.to("cuda:0")
    preprocess_seconds = time.perf_counter() - preprocess_start

    print("[3/3] 执行推理……")

    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.synchronize()
    inference_start = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_start

    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(
            inputs.input_ids,
            generated_ids,
        )
    ]

    prediction = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    output_tokens = len(generated_ids_trimmed[0])

    if inference_seconds > 0:
        tokens_per_second = output_tokens / inference_seconds
    else:
        tokens_per_second = 0.0

    peak_memory_gib = (
        torch.cuda.max_memory_allocated(0) / 1024 ** 3
    )

    if args.reference is None:
        exact_match = None
    else:
        exact_match = (
            prediction.strip() == args.reference.strip()
        )

    try:
        relative_image_path = str(
            image_path.relative_to(PROJECT_ROOT)
        )
    except ValueError:
        relative_image_path = str(image_path)

    result = {
        "id": args.id,
        "model": "Qwen/Qwen3-VL-4B-Instruct",
        "image": relative_image_path,
        "image_sha256": calculate_sha256(image_path),
        "question": args.question,
        "reference": args.reference,
        "prediction": prediction,
        "exact_match": exact_match,
        "model_load_seconds": round(
            model_load_seconds,
            4,
        ),
        "preprocess_seconds": round(
            preprocess_seconds,
            4,
        ),
        "inference_seconds": round(
            inference_seconds,
            4,
        ),
        "output_tokens": output_tokens,
        "tokens_per_second": round(
            tokens_per_second,
            4,
        ),
        "model_memory_gib": round(
            model_memory_gib,
            4,
        ),
        "peak_memory_gib": round(
            peak_memory_gib,
            4,
        ),
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    result_path = RESULT_DIR / f"{args.id}.json"

    with result_path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 60)
    print("测试结果")
    print("=" * 60)
    print(f"模型输出：{prediction}")

    if args.reference is not None:
        print(f"标准答案：{args.reference}")
        print(f"完全匹配：{exact_match}")

    print(f"模型加载：{model_load_seconds:.4f}秒")
    print(f"图片预处理：{preprocess_seconds:.4f}秒")
    print(f"模型推理：{inference_seconds:.4f}秒")
    print(f"生成速度：{tokens_per_second:.2f} token/s")
    print(f"峰值显存：{peak_memory_gib:.2f} GiB")
    print(f"结果保存：{result_path}")


if __name__ == "__main__":
    main()
