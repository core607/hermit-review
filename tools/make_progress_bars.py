"""生成进度条图片 assets/progress/bar-0 … bar-10（.svg 和 .png），第 n 张是 n/10。

平台渲染不了表情拼的进度条时，把这些图放进平台能访问的仓库，ProgressBoard 传 bar_image 指向它们。
用法：python3 tools/make_progress_bars.py（PNG 需要 Pillow）
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets" / "progress"
W, H = 240, 12            # 显示尺寸
TRACK, FILL = "#E6E8EB", "#3B82F6"
STEPS = 10


def svg(step: int) -> str:
    fill_w = W * step / STEPS
    bar = "" if step == 0 else f'<rect width="{fill_w:g}" height="{H}" rx="{H / 2:g}" fill="{FILL}"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
            f'<rect width="{W}" height="{H}" rx="{H / 2:g}" fill="{TRACK}"/>{bar}</svg>\n')


def png(step: int, path: Path, scale: int = 2) -> None:
    from PIL import Image, ImageDraw
    big = 4 * scale  # 先放大画再缩小，边缘平滑
    w, h = W * big, H * big
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=TRACK)
    if step:
        d.rounded_rectangle((0, 0, round(w * step / STEPS) - 1, h - 1), radius=h // 2, fill=FILL)
    img.resize((W * scale, H * scale), Image.LANCZOS).save(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for step in range(STEPS + 1):
        (OUT / f"bar-{step}.svg").write_text(svg(step))
        png(step, OUT / f"bar-{step}.png")
    print(OUT)
