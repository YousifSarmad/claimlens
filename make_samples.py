"""Draw two fictional medical receipts into samples/. Run once: uv run make_samples.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FONT = "/System/Library/Fonts/Menlo.ttc"  # ships with macOS
OUT = Path(__file__).parent / "samples"

RECEIPTS = {
    "clinic": ("MAPLE FAMILY CLINIC", "120 King St W, Toronto ON", "2026-11-18  14:32",
               [("Consultation", "1", "85.00"), ("Lab panel", "1", "42.50")], "127.50", None),
    "pharmacy": ("LAKESHORE PHARMACY", "88 Lake Shore Blvd, Toronto ON", "2026-11-20  09:05",
                 [("Amoxicillin 500mg", "1", "18.40"), ("Dispensing fee", "1", "12.99"),
                  ("Saline spray", "2", "15.98")], "47.37", None),
}


def draw(name, header, address, when, items, total, _):
    w, h = 900, 520 + 70 * len(items)
    img = Image.new("RGB", (w, h), (250, 250, 246))
    d = ImageDraw.Draw(img)
    big, f = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT, 32)
    y = 50
    for text, font in ((header, big), (address, f), (when, f)):
        d.text((w // 2, y), text, font=font, fill=(20, 20, 20), anchor="mt")
        y += 60
    y += 20
    d.line((50, y, w - 50, y), fill=(120, 120, 120), width=2)
    y += 30
    for nm, cnt, price in items:
        d.text((60, y), f"{cnt} {nm}", font=f, fill=(20, 20, 20))
        d.text((w - 60, y), price, font=f, fill=(20, 20, 20), anchor="ra")
        y += 70
    d.line((50, y, w - 50, y), fill=(120, 120, 120), width=2)
    y += 30
    for label, val in (("SUBTOTAL", total), ("TOTAL", total)):
        d.text((60, y), label, font=big if label == "TOTAL" else f, fill=(20, 20, 20))
        d.text((w - 60, y), val, font=big if label == "TOTAL" else f, fill=(20, 20, 20), anchor="ra")
        y += 70
    d.text((w // 2, y + 20), "THANK YOU", font=f, fill=(20, 20, 20), anchor="mt")
    OUT.mkdir(exist_ok=True)
    img.save(OUT / f"{name}.png")


for name, r in RECEIPTS.items():
    draw(name, *r)

# A faded, tilted, blurry photo of the pharmacy receipt: should be routed to manual entry.
bad = Image.open(OUT / "pharmacy.png").rotate(7, expand=True, fillcolor=(205, 200, 190))
bad = ImageEnhance.Contrast(bad.filter(ImageFilter.GaussianBlur(3.2))).enhance(0.35)
bad.save(OUT / "pharmacy_faded.png")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
