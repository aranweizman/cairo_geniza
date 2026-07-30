"""Render the Hebrew parts of the LLM prompt and a few qualitative correction
examples as images, so they can be \\includegraphics'd into a pdflatex paper
that otherwise cannot render Hebrew."""
from PIL import Image, ImageDraw, ImageFont
from bidi.algorithm import get_display

REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def he(s):  # visual order for RTL display
    return get_display(s)

def render(lines, out, width=1100, pad=28, lh=34, fs=22):
    """lines: list of (text, kind) where kind in {'head','he','en','gap'}."""
    font = ImageFont.truetype(REG, fs)
    fontb = ImageFont.truetype(BOLD, fs)
    fonth = ImageFont.truetype(BOLD, fs + 2)
    n = sum(1 for _, k in lines if k != "gap") + sum(0.5 for _, k in lines if k == "gap")
    H = int(pad * 2 + lh * (len(lines)))
    img = Image.new("RGB", (width, H), "white")
    d = ImageDraw.Draw(img)
    y = pad
    for text, kind in lines:
        if kind == "gap":
            y += lh // 2; continue
        if kind == "head":
            d.text((pad, y), text, font=fonth, fill="#1F4E79")
        elif kind == "he":
            vis = he(text)
            w = d.textlength(vis, font=font)
            d.text((width - pad - w, y), vis, font=font, fill="#111111")  # right-align
        elif kind == "label":  # english label (left) + hebrew (right)
            lab, hebrew = text
            d.text((pad, y), lab, font=fontb, fill="#666666")
            vis = he(hebrew)
            w = d.textlength(vis, font=font)
            d.text((width - pad - w, y), vis, font=font, fill="#111111")
        else:  # english
            d.text((pad, y), text, font=font, fill="#111111")
        y += lh
    img.save(out)
    print("saved", out, img.size)

# ---- 1) Hebrew parts of the prompt (hints + few-shot examples) ----------------
hint_pairs = [
    ("א","י / ו / ה"), ("ו","י / א / ל"), ("י","ו / א / ה"), ("ל","י / א / ו"),
    ("ה","ת / א / י"), ("ר","ד"), ("ד","ר"), ("ב","כ"), ("כ","ב"),
    ("נ","ו / ל"), ("ת","ה"), ("מ","א"),
]
lines = [("OCR confusion hints appended to the prompt", "head"),
         ("(“when you see the left letter, the intended letter is often one on the right”)", "en"),
         ("", "gap")]
for a, b in hint_pairs:
    lines.append((f"{a}  →  {b}", "he"))
lines += [("", "gap"), ("Three in-context examples appended to the prompt", "head"), ("", "gap")]
examples = [
    ("OCR:", "ליצירת והערים עליו אברהם הלוי בר"),
    ("Correct:", "ליצירה והעדים עליו אברהם הלוי בן"),
    ("", ""),
    ("OCR:", "מני אדם ושק ברדי עליך ועל זרבך ככת בי אצק מים על עמא ונוילים"),
    ("Correct:", "בני אדם ויצק ברכליך ועל זרעך ככת' כי אצק מים על צמא ונוזלים"),
]
for lab, htxt in examples:
    if not lab:
        lines.append(("", "gap")); continue
    lines.append(((lab, htxt), "label"))
render(lines, "prompt_hebrew_parts.png", width=1150)

# ---- 2) qualitative correction examples (Sonnet 4.6) --------------------------
ex = [
    ("בשם אלה אליחמאן אליהים", "בשם אלה אלרחמאן אלרחים", "בשם אלה אלרחמאן אלרחים"),
    ("ולעלם ודן וי יהוי ליכי מני ספר", "יומא דנן ולעלם ודן יהוי ליכי מני ספר", "יומא דנן ולעלם ודן די יהוי ליכי מני ספר"),
    ("בקא סבעת אעשר בהזר ומאיתיו וכמסין דפול", "בקא סבעה עשר בהאר ומאיתין וכמסין רטל", "תבקא סבעה אעשר בהאר ומאיתין וכמסין רטל"),
]
lines = [("Qualitative corrections (Claude Sonnet 4.6)", "head"), ("", "gap")]
for ocr, cor, ref in ex:
    lines.append((("OCR   ", ocr), "label"))
    lines.append((("Claude", cor), "label"))
    lines.append((("Gold  ", ref), "label"))
    lines.append(("", "gap"))
render(lines, "llm_examples.png", width=1150)
