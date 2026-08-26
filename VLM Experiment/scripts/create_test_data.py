import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_ROOT / "images"
DATA_DIR = PROJECT_ROOT / "data"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int):
    """优先加载服务器上常见的字体。"""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]

    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)

    return ImageFont.load_default()


FONT_SMALL = load_font(24)
FONT_MEDIUM = load_font(32)
FONT_LARGE = load_font(44)


def new_canvas():
    return Image.new("RGB", (800, 600), "white")


def draw_centered_text(draw, position, text, font, fill="black"):
    """以给定位置为中心绘制文本。"""
    x, y = position
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.text(
        (x - width / 2, y - height / 2),
        text,
        font=font,
        fill=fill,
    )


questions = []


# ============================================================
# 1. 物体计数：5个红色圆形、3个蓝色正方形
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

red_positions = [
    (120, 130),
    (300, 120),
    (500, 140),
    (210, 330),
    (590, 350),
]

blue_positions = [
    (400, 300),
    (110, 480),
    (680, 480),
]

for x, y in red_positions:
    draw.ellipse(
        (x - 40, y - 40, x + 40, y + 40),
        fill="#e74c3c",
        outline="black",
        width=3,
    )

for x, y in blue_positions:
    draw.rectangle(
        (x - 40, y - 40, x + 40, y + 40),
        fill="#3498db",
        outline="black",
        width=3,
    )

image.save(IMAGE_DIR / "count_01.png")

questions.append(
    {
        "id": "count_01",
        "task": "object_counting",
        "image": "images/count_01.png",
        "question": "图中有多少个红色圆形？只回答数字。",
        "reference": "5",
        "answer_type": "integer",
    }
)


# ============================================================
# 2. 物体计数：6个绿色三角形、2个橙色圆形
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

triangle_positions = [
    (120, 130),
    (300, 130),
    (480, 130),
    (210, 330),
    (390, 330),
    (570, 330),
]

for x, y in triangle_positions:
    draw.polygon(
        [
            (x, y - 45),
            (x - 45, y + 40),
            (x + 45, y + 40),
        ],
        fill="#2ecc71",
        outline="black",
    )

for x, y in [(130, 500), (650, 500)]:
    draw.ellipse(
        (x - 40, y - 40, x + 40, y + 40),
        fill="#f39c12",
        outline="black",
        width=3,
    )

image.save(IMAGE_DIR / "count_02.png")

questions.append(
    {
        "id": "count_02",
        "task": "object_counting",
        "image": "images/count_02.png",
        "question": "图中有多少个绿色三角形？只回答数字。",
        "reference": "6",
        "answer_type": "integer",
    }
)


# ============================================================
# 3. OCR：会议通知
# OCR = Optical Character Recognition，光学字符识别
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

draw.rounded_rectangle(
    (80, 70, 720, 530),
    radius=20,
    fill="#f8f9fa",
    outline="#2c3e50",
    width=4,
)

draw_centered_text(
    draw,
    (400, 140),
    "AI STUDY GROUP",
    FONT_LARGE,
    "#1f4e79",
)

notice_lines = [
    "Date: July 24, 2026",
    "Time: 14:30",
    "Room: A-201",
    "Topic: Vision-Language Models",
]

for index, line in enumerate(notice_lines):
    draw.text(
        (150, 220 + index * 65),
        line,
        font=FONT_MEDIUM,
        fill="black",
    )

image.save(IMAGE_DIR / "ocr_01.png")

questions.append(
    {
        "id": "ocr_01",
        "task": "ocr",
        "image": "images/ocr_01.png",
        "question": "请读取图片中的会议通知。会议房间号是什么？只回答房间号。",
        "reference": "A-201",
        "answer_type": "exact",
    }
)


# ============================================================
# 4. OCR：费用清单
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

draw.rectangle(
    (100, 60, 700, 540),
    fill="#fffdf5",
    outline="black",
    width=3,
)

draw_centered_text(draw, (400, 120), "LAB SUPPLIES", FONT_LARGE)

invoice_lines = [
    ("Cable", "18.50"),
    ("Adapter", "35.00"),
    ("Sensor", "75.00"),
]

draw.line((150, 175, 650, 175), fill="black", width=2)

for index, (item, price) in enumerate(invoice_lines):
    y = 220 + index * 70
    draw.text((160, y), item, font=FONT_MEDIUM, fill="black")
    draw.text((520, y), price, font=FONT_MEDIUM, fill="black")

draw.line((150, 425, 650, 425), fill="black", width=2)
draw.text((160, 455), "TOTAL", font=FONT_LARGE, fill="#b22222")
draw.text((500, 455), "128.50", font=FONT_LARGE, fill="#b22222")

image.save(IMAGE_DIR / "ocr_02.png")

questions.append(
    {
        "id": "ocr_02",
        "task": "ocr",
        "image": "images/ocr_02.png",
        "question": "请读取图片中的费用清单。TOTAL对应的数值是多少？只回答数字。",
        "reference": "128.50",
        "answer_type": "number",
    }
)


# ============================================================
# 5. 柱状图理解
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

draw_centered_text(
    draw,
    (400, 55),
    "Category Scores",
    FONT_LARGE,
)

left = 110
bottom = 510
top = 110
right = 730

draw.line((left, top, left, bottom), fill="black", width=4)
draw.line((left, bottom, right, bottom), fill="black", width=4)

categories = ["A", "B", "C", "D"]
values = [42, 57, 35, 64]
colors = ["#3498db", "#2ecc71", "#f39c12", "#9b59b6"]

maximum_axis_value = 70
bar_width = 90
gap = 55

for index, (category, value, color) in enumerate(
    zip(categories, values, colors)
):
    x1 = left + 60 + index * (bar_width + gap)
    x2 = x1 + bar_width
    bar_height = int(value / maximum_axis_value * 350)
    y1 = bottom - bar_height

    draw.rectangle(
        (x1, y1, x2, bottom),
        fill=color,
        outline="black",
        width=2,
    )

    draw_centered_text(
        draw,
        ((x1 + x2) / 2, y1 - 25),
        str(value),
        FONT_SMALL,
    )

    draw_centered_text(
        draw,
        ((x1 + x2) / 2, bottom + 35),
        category,
        FONT_MEDIUM,
    )

image.save(IMAGE_DIR / "chart_01.png")

questions.append(
    {
        "id": "chart_01",
        "task": "chart_understanding",
        "image": "images/chart_01.png",
        "question": "根据柱状图，数值最高的是哪个类别？只回答类别字母。",
        "reference": "D",
        "answer_type": "exact",
    }
)


# ============================================================
# 6. 折线图理解
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

draw_centered_text(
    draw,
    (400, 55),
    "Annual Value",
    FONT_LARGE,
)

left = 110
bottom = 500
top = 110
right = 720

draw.line((left, top, left, bottom), fill="black", width=4)
draw.line((left, bottom, right, bottom), fill="black", width=4)

years = ["2021", "2022", "2023", "2024"]
values = [20, 28, 25, 40]

points = []

for index, (year, value) in enumerate(zip(years, values)):
    x = left + 80 + index * 160
    y = bottom - int(value / 50 * 350)
    points.append((x, y))

    draw_centered_text(
        draw,
        (x, bottom + 35),
        year,
        FONT_SMALL,
    )

    draw_centered_text(
        draw,
        (x, y - 28),
        str(value),
        FONT_SMALL,
    )

for index in range(len(points) - 1):
    draw.line(
        (*points[index], *points[index + 1]),
        fill="#2980b9",
        width=6,
    )

for x, y in points:
    draw.ellipse(
        (x - 10, y - 10, x + 10, y + 10),
        fill="#e74c3c",
        outline="black",
        width=2,
    )

image.save(IMAGE_DIR / "chart_02.png")

questions.append(
    {
        "id": "chart_02",
        "task": "chart_understanding",
        "image": "images/chart_02.png",
        "question": "根据折线图，从2023年到2024年，数值增加了多少？只回答数字。",
        "reference": "15",
        "answer_type": "integer",
    }
)


# ============================================================
# 7. 空间关系：左侧
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

draw.ellipse(
    (130, 230, 290, 390),
    fill="#e74c3c",
    outline="black",
    width=4,
)

draw.rectangle(
    (510, 230, 670, 390),
    fill="#3498db",
    outline="black",
    width=4,
)

draw_centered_text(draw, (210, 440), "Red circle", FONT_SMALL)
draw_centered_text(draw, (590, 440), "Blue square", FONT_SMALL)

image.save(IMAGE_DIR / "spatial_01.png")

questions.append(
    {
        "id": "spatial_01",
        "task": "spatial_reasoning",
        "image": "images/spatial_01.png",
        "question": "红色圆形位于蓝色正方形的哪一侧？只回答“左侧”或“右侧”。",
        "reference": "左侧",
        "answer_type": "exact",
    }
)


# ============================================================
# 8. 空间关系：上方
# ============================================================

image = new_canvas()
draw = ImageDraw.Draw(image)

draw.polygon(
    [
        (400, 90),
        (310, 250),
        (490, 250),
    ],
    fill="#2ecc71",
    outline="black",
)

draw.rectangle(
    (270, 370, 530, 500),
    fill="#f1c40f",
    outline="black",
    width=4,
)

draw_centered_text(draw, (400, 290), "Green triangle", FONT_SMALL)
draw_centered_text(draw, (400, 540), "Yellow rectangle", FONT_SMALL)

image.save(IMAGE_DIR / "spatial_02.png")

questions.append(
    {
        "id": "spatial_02",
        "task": "spatial_reasoning",
        "image": "images/spatial_02.png",
        "question": "绿色三角形位于黄色矩形的什么方向？只回答“上方”或“下方”。",
        "reference": "上方",
        "answer_type": "exact",
    }
)


# ============================================================
# 写入JSONL文件
# JSONL：JSON Lines，每一行是一个独立的JSON对象
# ============================================================

question_file = DATA_DIR / "questions.jsonl"

with question_file.open("w", encoding="utf-8") as file:
    for question in questions:
        file.write(
            json.dumps(question, ensure_ascii=False) + "\n"
        )

print(f"Created {len(questions)} images.")
print(f"Images: {IMAGE_DIR}")
print(f"Questions: {question_file}")