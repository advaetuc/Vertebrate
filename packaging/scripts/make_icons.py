"""Generate Vertebrate's Windows and macOS application icons with Pillow."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

SIZE = 1024
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def draw_icon() -> Image.Image:
    icon = Image.new("RGBA", (SIZE, SIZE))
    ImageDraw.Draw(icon).rounded_rectangle((64, 64, 959, 959), radius=192, fill="#0B0F14")

    # Proportions from LogoMark, sized so the gaps remain visible at 16 px.
    widths, height, gap = (12, 17, 22, 17, 12), 5, 2.4
    scale = 18
    mark_height = round((len(widths) * height + (len(widths) - 1) * gap) * scale)
    mask = Image.new("L", (SIZE, mark_height))
    draw = ImageDraw.Draw(mask)
    for index, width in enumerate(widths):
        half = width * scale // 2
        y = round(index * (height + gap) * scale)
        draw.rounded_rectangle((SIZE // 2 - half, y, SIZE // 2 + half - 1, y + height * scale - 1),
                               radius=round(height * scale / 2), fill=255)
    ramp = Image.linear_gradient("L").resize(mask.size)
    gradient = ImageOps.colorize(ramp, "#2DD4BF", "#38BDF8")
    icon.paste(gradient, (0, (SIZE - mark_height) // 2), mask)
    return icon


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    icon = draw_icon()
    icon.save(args.out / "vertebrate.ico", sizes=[(size, size) for size in ICO_SIZES])
    icon.save(args.out / "vertebrate.icns")
    print(f"Generated vertebrate.ico and vertebrate.icns in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
