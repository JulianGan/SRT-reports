"""
这是用来生成对比图的，不用在意。
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/mnt/workspace/slideredit_repro")
EXP = ROOT / "experiments" / "gstlora_transfer"
OUT = EXP / "gstlora_transfer_4x5_board.png"

ROWS = [
    ("laugh", "make the person laugh"),
    ("curly", "make the hair curly"),
    ("sad", "make the person sad"),
    ("thicker_lines", "make the lines thicker"),
]

COLS = [
    ("alpha_pos_1.png", "1.0"),
    ("alpha_pos_0p5.png", "0.5"),
    ("alpha_pos_0.png", "0.0"),
    ("alpha_neg_0p5.png", "-0.5"),
    ("alpha_neg_1.png", "-1.0"),
]

# 版式参数
thumb_w = 240
thumb_h = 240
left_label_w = 260
top_header_h = 70
bottom_margin = 20
right_margin = 20
left_margin = 20
top_margin = 20
row_gap = 20
col_gap = 16
title_h = 70

canvas_w = (
    left_margin
    + left_label_w
    + len(COLS) * thumb_w
    + (len(COLS) - 1) * col_gap
    + right_margin
)
canvas_h = (
    top_margin
    + title_h
    + top_header_h
    + len(ROWS) * thumb_h
    + (len(ROWS) - 1) * row_gap
    + bottom_margin
)

canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
draw = ImageDraw.Draw(canvas)

# 字体
try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    font_header = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except:
    font_title = ImageFont.load_default()
    font_header = ImageFont.load_default()
    font_label = ImageFont.load_default()
    font_small = ImageFont.load_default()

# 标题
title = "GSTLoRA Transfer on Anime Input (4x5 Comparison)"
draw.text((left_margin, top_margin), title, fill="black", font=font_title)

# 列标题
header_y = top_margin + title_h
for j, (_, col_label) in enumerate(COLS):
    x = left_margin + left_label_w + j * (thumb_w + col_gap)
    draw.rectangle(
        [x, header_y, x + thumb_w, header_y + top_header_h - 10],
        outline="black",
        width=2
    )
    bbox = draw.textbbox((0, 0), col_label, font=font_header)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(
        (x + (thumb_w - tw) / 2, header_y + (top_header_h - 10 - th) / 2),
        col_label,
        fill="black",
        font=font_header,
    )

# 左上角说明
bbox = draw.textbbox((0, 0), "Prompt / Alpha", font=font_header)
tw = bbox[2] - bbox[0]
th = bbox[3] - bbox[1]
draw.rectangle(
    [left_margin, header_y, left_margin + left_label_w - 10, header_y + top_header_h - 10],
    outline="black",
    width=2
)
draw.text(
    (left_margin + 16, header_y + (top_header_h - 10 - th) / 2),
    "Prompt / Alpha",
    fill="black",
    font=font_header,
)

# 每一行
for i, (exp_name, prompt) in enumerate(ROWS):
    y = top_margin + title_h + top_header_h + i * (thumb_h + row_gap)

    # 行标签
    label_box = [left_margin, y, left_margin + left_label_w - 10, y + thumb_h]
    draw.rectangle(label_box, outline="black", width=2)

    # 折行显示 prompt
    words = prompt.split()
    lines = []
    current = ""
    for word in words:
        test = word if not current else current + " " + word
        bb = draw.textbbox((0, 0), test, font=font_label)
        if bb[2] - bb[0] <= left_label_w - 40:
            current = test
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    total_text_h = len(lines) * 28
    yy = y + (thumb_h - total_text_h) / 2
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=font_label)
        tw = bb[2] - bb[0]
        draw.text(
            (left_margin + 16, yy),
            line,
            fill="black",
            font=font_label,
        )
        yy += 28

    # 5 张结果图
    for j, (fname, _) in enumerate(COLS):
        x = left_margin + left_label_w + j * (thumb_w + col_gap)
        img_path = EXP / exp_name / "outputs" / fname

        if img_path.exists():
            img = Image.open(img_path).convert("RGB")
            img.thumbnail((thumb_w, thumb_h))
            bg = Image.new("RGB", (thumb_w, thumb_h), "white")
            px = (thumb_w - img.width) // 2
            py = (thumb_h - img.height) // 2
            bg.paste(img, (px, py))
        else:
            bg = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
            tmp_draw = ImageDraw.Draw(bg)
            msg = "MISSING"
            bb = tmp_draw.textbbox((0, 0), msg, font=font_header)
            tw = bb[2] - bb[0]
            th = bb[3] - bb[1]
            tmp_draw.text(
                ((thumb_w - tw) / 2, (thumb_h - th) / 2),
                msg,
                fill="red",
                font=font_header,
            )

        canvas.paste(bg, (x, y))
        draw.rectangle([x, y, x + thumb_w, y + thumb_h], outline="black", width=2)

# 底部备注
footer = "Rows: prompt types   Columns: slider alpha values   Input image shown separately in slides"
bbox = draw.textbbox((0, 0), footer, font=font_small)
draw.text(
    (left_margin, canvas_h - bottom_margin - (bbox[3] - bbox[1])),
    footer,
    fill="black",
    font=font_small,
)

canvas.save(OUT)
print("BOARD_SAVED:", OUT)
