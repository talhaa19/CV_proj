"""Figure 10: real screenshots of the OncoScope 3D workstation, composed.

Inputs are the unedited captures written by
submission_final/04_Verification/app_tour/capture_app.js (see capture_log.txt
there). Panels are only scaled and placed; nothing is drawn onto the pages
except a small panel letter.

    py -3.14 -I submission_final/01_Report/figures/src/compose_fig10.py <repo root>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
shots = root / "submission_final" / "04_Verification" / "app_tour" / "screens"
out = root / "submission_final" / "01_Report" / "figures"
DPI, W_IN, GAP = 300, 7.0, 14
W = int(W_IN * DPI)
font = ImageFont.truetype("C:/Windows/Fonts/timesbd.ttf", 34)


def load(name: str, width: int) -> Image.Image:
    im = Image.open(shots / f"{name}.png").convert("RGB")
    return im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)


def tag(canvas: Image.Image, xy, letter: str) -> None:
    d = ImageDraw.Draw(canvas)
    x, y = xy
    d.rectangle([x, y, x + 44, y + 44], fill="white", outline="#2B2F33", width=2)
    d.text((x + 22, y + 22), letter, fill="#2B2F33", font=font, anchor="mm")


big_w = int((W - GAP) * 0.655)
small_w = W - GAP - big_w
viewer = load("app_05_viewer_complete", big_w)
up_c = load("app_03_upload_complete", small_w)
up_m = load("app_08_upload_missing_t1gd", small_w)
bottom_w = (W - 2 * GAP) // 3
home, research, system = (load(n, bottom_w) for n in ("app_01_home", "app_10_research", "app_12_system"))
top_h = max(viewer.height, up_c.height + GAP + up_m.height)
H = top_h + GAP + max(home.height, research.height, system.height)
canvas = Image.new("RGB", (W, H), "white")
canvas.paste(viewer, (0, 0))
canvas.paste(up_c, (big_w + GAP, 0))
canvas.paste(up_m, (big_w + GAP, up_c.height + GAP))
y2 = top_h + GAP
for i, im in enumerate((home, research, system)):
    canvas.paste(im, (i * (bottom_w + GAP), y2))
for letter, xy in (("a", (8, 8)), ("b", (big_w + GAP + 8, 8)), ("c", (big_w + GAP + 8, up_c.height + GAP + 8)),
                   ("d", (8, y2 + 8)), ("e", (bottom_w + GAP + 8, y2 + 8)), ("f", (2 * (bottom_w + GAP) + 8, y2 + 8))):
    tag(canvas, xy, letter)
canvas.save(out / "fig10_application.png", dpi=(DPI, DPI), optimize=True)
print(canvas.size, f"{canvas.size[1] / DPI:.2f} in tall")
