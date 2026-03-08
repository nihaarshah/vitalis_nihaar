"""Generate placeholder Path A / Path B images into sample_assets for demo backup.
Run from repo root. Uses PIL if available, else writes minimal PNGs."""
from pathlib import Path

def main():
    assets = Path(__file__).resolve().parent.parent / "sample_assets"
    assets.mkdir(exist_ok=True)
    try:
        from PIL import Image, ImageDraw, ImageFont
        def make_image(label: str) -> bytes:
            import io
            w, h = 512, 512
            img = Image.new("RGB", (w, h), color=(240, 248, 255))
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
            except Exception:
                font = ImageFont.load_default()
            if hasattr(draw, "textbbox"):
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            else:
                tw, th = draw.textsize(label, font=font)
            draw.text(((w - tw) // 2, (h - th) // 2), label, fill=(70, 70, 70), font=font)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        img_a = make_image("Path A: You in 5 years\n(no change)")
        img_b = make_image("Path B: You in 5 years\n(with intervention)")
    except ImportError:
        # Minimal 1x1 PNG
        import base64
        raw = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        img_a = img_b = raw
    (assets / "path_a_placeholder.png").write_bytes(img_a)
    (assets / "path_b_placeholder.png").write_bytes(img_b)
    print("Wrote path_a_placeholder.png and path_b_placeholder.png to sample_assets/")

if __name__ == "__main__":
    main()
