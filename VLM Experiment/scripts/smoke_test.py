import json
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "Qwen3-VL-4B-Instruct"
IMAGE_PATH = PROJECT_ROOT / "images" / "count_01.png"
RESULT_PATH = PROJECT_ROOT / "results" / "smoke_test.json"

QUESTION = "图中有多少个红色圆形？只回答数字。"


def check_files():
    """在加载模型前检查关键文件是否存在。"""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"模型目录不存在：{MODEL_PATH}\n"
            "请确认模型已经下载到正确位置。"
        )

    if not (MODEL_PATH / "config.json").exists():
        raise FileNotFoundError(
            f"缺少模型配置文件：{MODEL_PATH / 'config.json'}"
        )

    weight_files = list(MODEL_PATH.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(
            f"在 {MODEL_PATH} 中没有找到 .safetensors 权重文件。"
        )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"测试图片不存在：{IMAGE_PATH}"
        )


def gibibytes(byte_count: int) -> float:
    """将字节转换为GiB。"""
    return byte_count / (1024 ** 3)


def main():
    check_files()
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch没有检测到CUDA GPU。"
        )

    print("=" * 60)
    print("Qwen3-VL 单样本冒烟测试")
    print("=" * 60)
    print(f"PyTorch版本：{torch.__version__}")
    print(f"Transformers版本：{transformers.__version__}")
    print(f"PyTorch CUDA版本：{torch.version.cuda}")
    print(f"当前可见GPU数量：{torch.cuda.device_count()}")
    print(f"当前可见GPU：{torch.cuda.get_device_name(0)}")
    print(f"模型路径：{MODEL_PATH}")
    print(f"图片路径：{IMAGE_PATH}")
    print()

    # 记录模型加载时间
    print("[1/3] 正在加载Processor……")
    processor_start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    processor_time = time.perf_counter() - processor_start
    print(f"Processor加载完成：{processor_time:.2f}秒")

    print("[2/3] 正在加载模型到GPU……")
    model_start = time.perf_counter()

    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()

    torch.cuda.synchronize()
    model_load_time = time.perf_counter() - model_start

    model_memory_gib = gibibytes(
        torch.cuda.memory_allocated(0)
    )

    print(f"模型加载完成：{model_load_time:.2f}秒")
    print(f"模型当前占用显存：{model_memory_gib:.2f} GiB")

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "url": str(IMAGE_PATH.resolve()),
                },
                {
                    "type": "text",
                    "text": QUESTION,
                },
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    # CUDA_VISIBLE_DEVICES=1之后，物理GPU 1会映射成程序中的cuda:0
    inputs = inputs.to("cuda:0")

    print("[3/3] 正在执行单张图片推理……")

    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.synchronize()
    inference_start = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )

    torch.cuda.synchronize()
    inference_time = time.perf_counter() - inference_start

    # 去掉输入提示词对应的token，只保留模型新生成的部分
    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(
            inputs.input_ids,
            generated_ids,
        )
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    output_token_count = len(generated_ids_trimmed[0])

    if inference_time > 0:
        tokens_per_second = output_token_count / inference_time
    else:
        tokens_per_second = 0.0

    peak_memory_gib = gibibytes(
        torch.cuda.max_memory_allocated(0)
    )

    is_correct = output_text.strip() == "5"

    result = {
        "model": "Qwen/Qwen3-VL-4B-Instruct",
        "image": "images/count_01.png",
        "question": QUESTION,
        "reference": "5",
        "prediction": output_text,
        "correct": is_correct,
        "processor_load_seconds": round(processor_time, 4),
        "model_load_seconds": round(model_load_time, 4),
        "inference_seconds": round(inference_time, 4),
        "output_tokens": output_token_count,
        "tokens_per_second": round(tokens_per_second, 4),
        "model_memory_gib": round(model_memory_gib, 4),
        "peak_memory_gib": round(peak_memory_gib, 4),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "pytorch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "bfloat16",
        },
    }

    with RESULT_PATH.open("w", encoding="utf-8") as file:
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
    print(f"问题：{QUESTION}")
    print("标准答案：5")
    print(f"模型输出：{output_text}")
    print(f"是否正确：{is_correct}")
    print(f"推理耗时：{inference_time:.4f}秒")
    print(f"生成token数：{output_token_count}")
    print(f"生成速度：{tokens_per_second:.2f} token/s")
    print(f"推理峰值显存：{peak_memory_gib:.2f} GiB")
    print(f"结果文件：{RESULT_PATH}")


if __name__ == "__main__":
    main()