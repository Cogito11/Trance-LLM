"""Build new, text-based documents in memory. Only Workspace.apply commits their bytes."""
from __future__ import annotations

import csv
from html import escape
from io import BytesIO, StringIO
import math
from pathlib import Path
import re


def _blocks(content):
    for line in content.splitlines():
        match = re.match(r"^(#{1,3}|[-*])\s+(.+)", line)
        if not match: yield "p", line
        elif match[1].startswith("#"): yield "h" + str(len(match[1])), match[2]
        else: yield "li", match[2]


def _word(content, output):
    from docx import Document
    doc = Document()
    for tag, text in _blocks(content):
        if tag.startswith("h"): doc.add_heading(text, int(tag[1]))
        else: doc.add_paragraph(text, style="List Bullet" if tag == "li" else None)
    doc.save(output)


def _pdf(content):
    from PySide6.QtCore import QBuffer, QIODevice, QMarginsF
    from PySide6.QtGui import QFontInfo, QGuiApplication, QPdfWriter, QTextDocument
    if not isinstance(QGuiApplication.instance(), QGuiApplication):
        raise ValueError("PDF creation requires the desktop app.")
    doc = QTextDocument()
    if not QFontInfo(doc.defaultFont()).family():
        raise ValueError("Qt could not find a font for PDF text. Check the system fonts or QT_QPA_FONTDIR.")
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    writer = QPdfWriter(buffer)
    writer.setCreator("TranceLLM")
    writer.setResolution(96)
    writer.setPageMargins(QMarginsF(20, 20, 20, 20))
    doc.setDefaultStyleSheet("body {font-size: 11pt;} h1,h2,h3 {color: #165762;} p {white-space: pre-wrap;}")
    body = []
    for tag, text in _blocks(content):
        if tag == "li": tag, text = "p", "•  " + text
        body.append(f"<{tag}>{escape(text)}</{tag}>")
    doc.setHtml("<body>" + "".join(body) + "</body>")
    doc.print_(writer)
    del writer
    return bytes(buffer.data())


def _slides(content, output):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    slides = re.split(r"(?m)^[ \t]*---[ \t]*$", content.strip())
    if len(slides) > 60: raise ValueError("Keep a deck to 60 slides or fewer.")
    deck = Presentation()
    deck.slide_width = Inches(13.333)
    for number, block in enumerate(slides, 1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines: raise ValueError(f"Give slide {number} a title.")
        title = lines[0].lstrip("# ")
        if len(title) > 85 or sum(max(1, math.ceil(len(line) / 60)) for line in lines[1:]) > 10:
            raise ValueError(f"Slide {number} is too full. Use a shorter title or split the points over more slides.")
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        def box(x, y, width, height):
            return slide.shapes.add_textbox(*map(Inches, (x, y, width, height))).text_frame
        head = box(.68, .46, 11.9, 1.3)
        head.word_wrap = True
        head.text = title
        font = head.paragraphs[0].font
        font.bold = True
        font.size = Pt(32 if len(title) <= 45 else 25)
        font.color.rgb = RGBColor.from_string("15324A")
        points = box(.75, 1.9, 11.85, 4.95)
        points.word_wrap = True
        for i, line in enumerate(lines[1:]):
            para = points.add_paragraph() if i else points.paragraphs[0]
            para.text = "•   " + re.sub(r"^[-*•]\s+", "", line)
            para.font.size = Pt(20)
            para.font.color.rgb = RGBColor.from_string("30495E")
            para.space_after = Pt(8)
        footer = box(.7, 6.9, 11.8, .4).paragraphs[0]
        footer.text = f"{number:02d}  /  {len(slides):02d}"
        footer.font.size = Pt(12)
        footer.font.bold = True
        footer.font.color.rgb = RGBColor.from_string("16766F")
    deck.save(output)


def _sheet(content, output):
    import xlsxwriter
    book = xlsxwriter.Workbook(output, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False})
    sheet = book.add_worksheet("Data")
    header = book.add_format({"bold": True, "font_color": "white", "bg_color": "#165762"})
    widths = {}
    try:
        for row, cells in enumerate(csv.reader(StringIO(content.strip()), strict=True)):
            if len(cells) > 256: raise ValueError("Use at most 256 columns.")
            for column, value in enumerate(cells):
                if len(value) > 32767: raise ValueError("One cell exceeds Excel’s character limit.")
                widths[column] = max(widths.get(column, 0), min(60, len(value) + 3))
                if row and re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", value) and len(value) <= 15:
                    sheet.write_number(row, column, float(value))
                else:
                    sheet.write_string(row, column, value, header if not row else None)
    except csv.Error as error:
        raise ValueError(f"Invalid CSV: {error}") from error
    if not widths: raise ValueError("Give a CSV with a header row.")
    for column, width in widths.items(): sheet.set_column(column, column, max(12, width))
    sheet.freeze_panes(1, 0)
    sheet.autofilter(0, 0, row, max(widths))
    book.close()


def create(name, content):
    suffix = Path(name).suffix.lower()
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    if not content.strip(): raise ValueError("Give the document some content.")
    if len(content.splitlines()) > 5000: raise ValueError("Use at most 5,000 lines.")
    if suffix == ".pdf": return _pdf(content)
    writer = {".docx": _word, ".pptx": _slides, ".xlsx": _sheet}.get(suffix)
    if not writer: raise ValueError("Choose a .pdf, .docx, .pptx or .xlsx file name.")
    output = BytesIO()
    writer(content, output)
    return output.getvalue()
