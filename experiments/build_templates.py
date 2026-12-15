"""Build raw multi-font A-Z template glyphs from system TrueType fonts + OpenCV Hershey fonts.

Generates ``ar_wordsearch/assets/ttf_glyphs.npz`` containing 64x64 grayscale
white-on-black raw glyph renders for A-Z across standard print fonts so the
runtime package depends strictly on OpenCV and NumPy.
"""

from pathlib import Path
import string
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WINDOWS_FONTS = [
    ("arial", r"C:\Windows\Fonts\arial.ttf"),
    ("arial_bold", r"C:\Windows\Fonts\arialbd.ttf"),
    ("calibri", r"C:\Windows\Fonts\calibri.ttf"),
    ("calibri_bold", r"C:\Windows\Fonts\calibrib.ttf"),
    ("verdana", r"C:\Windows\Fonts\verdana.ttf"),
    ("tahoma", r"C:\Windows\Fonts\tahoma.ttf"),
    ("times", r"C:\Windows\Fonts\times.ttf"),
    ("courier", r"C:\Windows\Fonts\cour.ttf"),
    ("segoe_ui", r"C:\Windows\Fonts\segoeui.ttf"),
]


def render_ttf_glyph(font_path: str, letter: str, size: int = 64) -> np.ndarray:
    """Render a single uppercase glyph white-on-black on a 64x64 canvas."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, int(size * 0.76))
    bbox = draw.textbbox((0, 0), letter, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    draw.text((x, y), letter, fill=255, font=font)
    return np.array(img, dtype=np.uint8)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "ar_wordsearch" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ttf_glyphs.npz"

    letters = list(string.ascii_uppercase)
    font_names = []
    glyphs = []

    for name, fpath in WINDOWS_FONTS:
        if not Path(fpath).exists():
            continue
        font_names.append(name)
        font_stack = [render_ttf_glyph(fpath, ch) for ch in letters]
        glyphs.append(np.stack(font_stack, axis=0))

    # Also include 2 OpenCV Hershey fonts in the saved bank for reference consistency
    hershey_fonts = [
        ("hershey_simplex", cv2.FONT_HERSHEY_SIMPLEX, 2),
        ("hershey_duplex", cv2.FONT_HERSHEY_DUPLEX, 2),
    ]
    for name, hfont, thick in hershey_fonts:
        font_names.append(name)
        font_stack = []
        for ch in letters:
            canvas = np.zeros((64, 64), dtype=np.uint8)
            (tw, th), _ = cv2.getTextSize(ch, hfont, 1.5, thick)
            org = ((64 - tw) // 2, (64 + th) // 2)
            cv2.putText(canvas, ch, org, hfont, 1.5, 255, thick, cv2.LINE_AA)
            font_stack.append(canvas)
        glyphs.append(np.stack(font_stack, axis=0))

    glyph_array = np.stack(glyphs, axis=0)  # (num_fonts, 26, 64, 64)
    np.savez_compressed(
        out_path,
        fonts=np.array(font_names),
        letters=np.array(letters),
        glyphs=glyph_array,
    )
    print(f"Saved {glyph_array.shape} glyphs for {len(font_names)} fonts -> {out_path}")


if __name__ == "__main__":
    main()
