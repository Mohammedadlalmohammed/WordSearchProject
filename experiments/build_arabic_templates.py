"""Build isolated 28-letter Arabic template glyphs from Windows TrueType fonts.

Generates ``ar_wordsearch/assets/arabic_glyphs.npz`` storing 80x80 white-on-black
raw glyph renders for all 28 isolated Arabic letters across clean Arabic fonts.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARABIC_LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")

ARABIC_FONTS = [
    ("tahoma", r"C:\Windows\Fonts\tahoma.ttf"),
    ("tahoma_bold", r"C:\Windows\Fonts\tahomabd.ttf"),
    ("segoe_ui", r"C:\Windows\Fonts\segoeui.ttf"),
    ("segoe_ui_bold", r"C:\Windows\Fonts\segoeuib.ttf"),
    ("arial", r"C:\Windows\Fonts\arial.ttf"),
    ("arial_bold", r"C:\Windows\Fonts\arialbd.ttf"),
    ("times", r"C:\Windows\Fonts\times.ttf"),
    ("times_bold", r"C:\Windows\Fonts\timesbd.ttf"),
]


def render_arabic_glyph(font_path: str, letter: str, size: int = 80) -> np.ndarray:
    """Render a single isolated Arabic letter centered white-on-black."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, int(size * 0.62))
    draw.text((size // 2, size // 2), letter, fill=255, font=font, anchor="mm")
    return np.array(img, dtype=np.uint8)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "ar_wordsearch" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "arabic_glyphs.npz"

    font_names = []
    glyphs = []
    for name, fpath in ARABIC_FONTS:
        if not Path(fpath).exists():
            continue
        font_names.append(name)
        font_stack = [render_arabic_glyph(fpath, ch) for ch in ARABIC_LETTERS]
        glyphs.append(np.stack(font_stack, axis=0))

    arr = np.stack(glyphs, axis=0)  # (num_fonts, 28, 80, 80)
    np.savez_compressed(
        out_path,
        fonts=np.array(font_names),
        letters=np.array(ARABIC_LETTERS),
        glyphs=arr,
    )
    print(f"Saved {arr.shape} Arabic glyphs for {len(font_names)} fonts -> {out_path}")


if __name__ == "__main__":
    main()
