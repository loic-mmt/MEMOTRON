from pathlib import Path
import re
from shutil import which
import subprocess
import sys

import emoji
from PIL import Image, ImageDraw, ImageFont


TERMINAL = False


def render_meme(image_path: Path, caption: str, output_path: Path) -> None:
    caption = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", caption)
    if TERMINAL:
        show_meme(image_path)
        print(caption)
        return

    caption = " ".join(emoji.replace_emoji(caption, replace=" ").split())
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    font_size = max(14, image.width // 20)
    font = ImageFont.load_default(size=font_size)
    text_width = font.getlength(caption)
    max_width = image.width * 0.9
    if text_width > max_width:
        font_size = max(1, int(font_size * max_width / text_width))
        font = ImageFont.load_default(size=font_size)

    ImageDraw.Draw(image).text(
        (image.width // 2, image.height - 12),
        caption,
        anchor="mb",
        font=font,
        fill="white",
        stroke_width=2,
        stroke_fill="black",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    print(output_path)


def show_meme(image_path: Path) -> None:
    chafa = which("chafa")
    if chafa is None or not sys.stdout.isatty():
        print(image_path)
        return

    result = subprocess.run(
        [
            chafa,
            "--format=symbols",
            "--scale=max",
            "--fit-width",
            "--work=9",
            "--color-extractor=median",
            str(image_path),
        ],
        check=False,
    )

    if result.returncode != 0:
        print(image_path)
