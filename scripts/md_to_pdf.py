"""docs/PROJE_ANLATIMI.md dosyasini Turkce karakter destekli PDF'e cevirir (reportlab).

Kullanim:
    python3 scripts/md_to_pdf.py docs/PROJE_ANLATIMI.md ~/Desktop/Proje_Anlatimi.pdf

Desteklenen Markdown: # / ## / ### basliklar, paragraflar, - ve 1. listeler (iç içe),
tablolar, ``` kod bloklari, > alinti, --- ayiraclar, **kalin**, *italik*, `kod`,
![aciklama](resim.jpg) resimler (ayni satirdaki birden fazla resim yan yana dizilir).
Istege bagli 3. arguman: sayfa altindaki etiket (varsayilan: "... — Teknik Anlatım").
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable, Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)

SUP = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Arial", SUP + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", SUP + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", SUP + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", SUP + "Arial Bold Italic.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-BoldItalic")
pdfmetrics.registerFont(TTFont("Menlo", "/System/Library/Fonts/Menlo.ttc", subfontIndex=0))

ACCENT = colors.HexColor("#1f4e79")
BODY = ParagraphStyle("body", fontName="Arial", fontSize=10, leading=14.5, spaceAfter=5)
H1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=22, leading=27, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=10)
H2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=14.5, leading=19, textColor=ACCENT, spaceBefore=12, spaceAfter=6)
H3 = ParagraphStyle("h3", fontName="Arial-Bold", fontSize=11.5, leading=15, textColor=colors.HexColor("#2e75b6"), spaceBefore=8, spaceAfter=4)
CELL = ParagraphStyle("cell", fontName="Arial", fontSize=8.6, leading=11)
CELL_H = ParagraphStyle("cellh", parent=CELL, fontName="Arial-Bold", textColor=colors.white)
QUOTE = ParagraphStyle("quote", parent=BODY, fontSize=10.5, leading=15.5, leftIndent=10, rightIndent=10,
                       backColor=colors.HexColor("#eef3f9"), borderColor=ACCENT, borderWidth=0.8, borderPadding=8,
                       spaceBefore=6, spaceAfter=12)
CODE = ParagraphStyle("code", fontName="Menlo", fontSize=7.4, leading=9.6, backColor=colors.HexColor("#f3f5f8"),
                      borderColor=colors.HexColor("#d0d7e2"), borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=9)


def inline(text: str) -> str:
    """Markdown satir ici bicimlerini reportlab mini-HTML'ine cevir."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font name="Menlo" size="8.6" color="#9c2d2d">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def bullet_style(level: int) -> ParagraphStyle:
    return ParagraphStyle(f"li{level}", parent=BODY, leftIndent=14 + 16 * level, bulletIndent=4 + 16 * level, spaceAfter=3)


def make_table(rows: list[list[str]], width: float) -> Table:
    n = len(rows[0])
    lens = [max(min(len(r[i]) if i < len(r) else 0, 60) for r in rows) + 4 for i in range(n)]
    widths = [width * l / sum(lens) for l in lens]
    data = [[Paragraph(inline(c), CELL_H if ri == 0 else CELL) for c in r + [""] * (n - len(r))] for ri, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f9")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d4")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8.6, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#4a5568"))


def image_row(line: str, base: Path, width: float) -> Table:
    """Bir satirdaki resimleri (alt yazilariyla) esit genislikte yan yana diz."""
    items = IMG_RE.findall(line)
    gap = 0.4 * cm
    col_w = (width - gap * (len(items) - 1)) / len(items)
    max_h = 7.5 * cm if len(items) > 1 else 9 * cm
    cells = []
    for caption, rel in items:
        img = Image(str((base / rel).resolve()))
        scale = min(col_w / img.imageWidth, max_h / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
        cells.append([img, Paragraph(inline(caption), CAPTION)])
    t = Table([cells], colWidths=[col_w + (gap if i < len(items) - 1 else 0) for i in range(len(items))])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    return t


def convert(md_path: Path, pdf_path: Path, label: str = "Kayıp Kişi Çoklu Kamera Video Arama — Teknik Anlatım") -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    page_w = A4[0] - 4 * cm
    story: list = []
    i = 0
    para: list[str] = []
    cover_pending = [False]

    def flush() -> None:
        if para:
            story.append(Paragraph(inline(" ".join(para)), BODY))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(block), CODE))
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            story += [make_table(rows, page_w), Spacer(1, 8)]
            continue
        elif IMG_RE.match(s):
            flush()
            story += [image_row(s, md_path.parent, page_w), Spacer(1, 8)]
        elif s.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            story.append(Paragraph(inline(" ".join(quote)), QUOTE))
            continue
        elif s.startswith("# "):
            flush()
            story += [Spacer(1, 7 * cm), Paragraph(inline(s[2:]), H1)]
            cover_pending[0] = True
        elif s.startswith("## "):
            flush()
            title = s[3:]
            if cover_pending[0]:  # '# ' basligindan hemen sonraki ilk '## ' kapak alt basligidir
                cover_pending[0] = False
                story += [Paragraph(inline(title), ParagraphStyle("sub", parent=H2, alignment=TA_CENTER, fontSize=13)),
                          Spacer(1, 0.6 * cm),
                          Paragraph("Bitirme Projesi — Görüntü İşleme", ParagraphStyle("c", parent=BODY, alignment=TA_CENTER)),
                          Paragraph("Aralık 2026", ParagraphStyle("c2", parent=BODY, alignment=TA_CENTER)),
                          PageBreak()]
            else:
                story.append(KeepTogether([Paragraph(inline(title), H2)]))
        elif s.startswith("### "):
            flush()
            story.append(Paragraph(inline(s[4:]), H3))
        elif s == "---":
            flush()
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#c9d3e0"), spaceBefore=6, spaceAfter=6))
        elif re.match(r"^\s*([-*]|\d+\.)\s+", ln):
            flush()
            indent = len(ln) - len(ln.lstrip(" "))
            level = indent // 4
            m = re.match(r"^\s*([-*]|\d+\.)\s+(.*)$", ln)
            marker, text = m.group(1), m.group(2)
            bullet = "•" if marker in "-*" else marker
            story.append(Paragraph(inline(text), bullet_style(level), bulletText=bullet))
        elif not s:
            flush()
        else:
            para.append(s)
        i += 1
    flush()

    def footer(canvas, doc) -> None:
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont("Arial", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.2 * cm, label)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Sayfa {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title=label)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/PROJE_ANLATIMI.md")
    dst = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / "Desktop" / "Proje_Anlatimi.pdf"
    convert(src, dst, *sys.argv[3:4])
    print("PDF olusturuldu:", dst)
