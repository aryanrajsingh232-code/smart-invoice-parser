"""
Generate a realistic sample invoice image so you can test the app without
hunting for a real bill. Produces sample_data/sample_invoice.png
"""
from PIL import Image, ImageDraw, ImageFont


def _font(size, bold=False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    W, H = 800, 1000
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    big, head, reg, small = _font(34, True), _font(20, True), _font(18), _font(15)

    d.text((40, 30), "TechNova Solutions Pvt Ltd", font=big, fill="black")
    d.text((40, 75), "221B, MG Road, Bengaluru, Karnataka 560001", font=small, fill="black")
    d.text((40, 95), "GSTIN: 29ABCDE1234F1Z5", font=small, fill="black")

    d.line((40, 130, W - 40, 130), fill="black", width=2)

    d.text((40, 150), "TAX INVOICE", font=head, fill="black")
    d.text((500, 150), "Invoice No: INV-2024-0789", font=reg, fill="black")
    d.text((500, 175), "Invoice Date: 15/03/2024", font=reg, fill="black")
    d.text((500, 200), "Due Date: 30/03/2024", font=reg, fill="black")

    d.text((40, 180), "Bill To:", font=reg, fill="black")
    d.text((40, 205), "Acme Retailers", font=reg, fill="black")

    # table header
    y = 280
    d.rectangle((40, y, W - 40, y + 30), fill="#222222")
    d.text((50, y + 6), "Description", font=small, fill="white")
    d.text((600, y + 6), "Amount", font=small, fill="white")

    items = [
        ("Web Development Services", "45000.00"),
        ("Cloud Hosting (Annual)", "12000.00"),
        ("UI/UX Design", "18000.00"),
        ("Maintenance & Support", "9000.00"),
    ]
    y += 40
    for desc, amt in items:
        d.text((50, y), desc, font=reg, fill="black")
        d.text((600, y), f"Rs {amt}", font=reg, fill="black")
        y += 32

    d.line((40, y + 10, W - 40, y + 10), fill="black", width=1)
    y += 30
    d.text((450, y), "Subtotal:", font=reg, fill="black")
    d.text((600, y), "Rs 84000.00", font=reg, fill="black")
    y += 30
    d.text((450, y), "GST (18%):", font=reg, fill="black")
    d.text((600, y), "Rs 15120.00", font=reg, fill="black")
    y += 35
    d.text((450, y), "Grand Total:", font=head, fill="black")
    d.text((600, y), "Rs 99120.00", font=head, fill="black")

    d.text((40, H - 60), "Thank you for your business!", font=small, fill="black")

    out = "sample_data/sample_invoice.png"
    img.save(out)
    print(f"✅ Saved {out}")


if __name__ == "__main__":
    import os
    os.makedirs("sample_data", exist_ok=True)
    main()
