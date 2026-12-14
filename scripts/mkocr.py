# synthetic screenshots with known text: terminal-like dark and editor-like light, 2560x1408 and 1683x1229
import random, json
from PIL import Image, ImageDraw, ImageFont
random.seed(7)
syl = "ka lo mi ne ru sa te vo pi da ge hu zo bri tan mor quel fen dra vix sol".split()
def word():
    r = random.random()
    if r < 0.15: return f"{random.randint(0, 99999):,}"
    if r < 0.25: return "0x" + "".join(random.choice("0123456789abcdef") for _ in range(random.randint(4, 8)))
    if r < 0.35: return "/" + "/".join("".join(random.choice(syl) for _ in range(2)) for _ in range(random.randint(2, 3)))
    if r < 0.45: return "_".join("".join(random.choice(syl) for _ in range(random.randint(1, 2))) for _ in range(2)) + f"_v{random.randint(1,9)}"
    w = "".join(random.choice(syl) for _ in range(random.randint(1, 3)))
    return w.capitalize() if random.random() < 0.2 else w
fonts = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
meta = []
for i, (W, H, dark, fs, fpath) in enumerate([(2560, 1408, True, 16, fonts[0]), (2560, 1408, False, 15, fonts[2]),
                                             (1683, 1229, True, 15, fonts[1]), (1683, 1229, False, 16, fonts[0]),
                                             (2560, 1408, True, 14, fonts[1]), (1920, 1080, False, 15, fonts[2])]):
    img = Image.new("RGB", (W, H), (24, 26, 33) if dark else (250, 250, 248))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(fpath, fs)
    lines = []
    y = 40
    for j in range(16):
        line = " ".join(word() for _ in range(random.randint(5, 9)))
        x = random.choice([40, 60, 120])
        d.text((x, y), line, font=f, fill=(220, 223, 228) if dark else (30, 30, 30))
        lines.append(line)
        y += int(fs * 1.9)
    img.save(f"/tmp/p3/ocr/ocr{i}.png")
    meta.append({"img": f"/tmp/p3/ocr/ocr{i}.png", "lines": lines})
json.dump(meta, open("/tmp/p3/ocr/truth.json", "w"), indent=1)
print(len(meta), "images;", meta[0]["lines"][0])
