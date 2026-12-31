"""Text views of portable documents and Office packages. Never open external relationships."""
from __future__ import annotations

import csv
from io import BytesIO, StringIO
from pathlib import Path
import posixpath
import re
import zipfile

SUFFIXES = (".pdf", ".docx", ".pptx", ".xlsx")
MAX_BYTES = 20 << 20
MAX_XML = 32 << 20
MAX_CHARS = 2_000_000
MAX_PARTS = 1000


def supported(name):
    return Path(name).suffix.lower() in SUFFIXES


def _pdf(data, page=None):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtPdf import QPdfDocument

    stream = QBuffer()
    stream.setData(data)
    stream.open(QIODevice.OpenModeFlag.ReadOnly)
    doc = QPdfDocument(None)
    doc.load(stream)
    try:
        if doc.status() != doc.Status.Ready:
            raise ValueError("The PDF could not be opened. Check for a password or a damaged file.")
        if doc.pageCount() > MAX_PARTS: raise ValueError("The PDF has more than 1,000 pages.")
        if page is not None and not 1 <= page <= doc.pageCount():
            raise ValueError(f"This PDF has {doc.pageCount()} pages.")
        for i in range(doc.pageCount()) if page is None else (page - 1,):
            text = doc.getAllText(i).text().strip()
            if text: yield f"[Page {i + 1}]\n{text}"
    finally:
        doc.close()


class _Office:
    """Parse only the main text parts. Bound both expanded XML and repeated references."""
    def __init__(self, archive):
        if len(archive.infolist()) > 5000: raise ValueError("Too many items in the document.")
        self.archive = archive
        self.remaining = MAX_XML

    def xml(self, path):
        from lxml import etree
        entry = self.archive.getinfo(path)
        if entry.file_size > self.remaining or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("The document is too complex or uses unsupported compression.")
        self.remaining -= entry.file_size
        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, collect_ids=False)
        root = etree.fromstring(self.archive.read(entry), parser)
        if root.getroottree().docinfo.doctype: raise ValueError("Document XML declarations with a DTD are unsupported.")
        return root

    def parts(self, base, main, tag, *, number=None, title=None):
        # Follow presentation/workbook order, which may differ from file numbering.
        links = self.xml(f"{base}/_rels/{main}.xml.rels")
        targets = {link.get("Id"): link.get("Target", "") for link in links if link.get("TargetMode") != "External"}
        root = self.xml(f"{base}/{main}.xml")
        for i, item in enumerate(root.iter("{*}" + tag), 1):
            if i > MAX_PARTS: raise ValueError("Too many slides or sheets.")
            if number is not None and number != i: continue
            if title and item.get("name", "").casefold() != title.casefold(): continue
            key = next((value for attr, value in item.attrib.items() if attr.endswith("}id")), None)
            if not key or key not in targets: continue
            target = posixpath.normpath(posixpath.join(base, targets[key])).lstrip("/")
            if not target.startswith(base + "/"): raise ValueError("Unexpected Office part.")
            yield i, item.get("name", ""), self.xml(target)

    @staticmethod
    def paragraphs(root):
        for paragraph in root.iter("{*}p"):
            words = []
            for node in paragraph.iter():
                if not isinstance(node.tag, str): continue
                tag = node.tag.rsplit("}", 1)[-1]
                if tag == "t": words.append(node.text or "")
                elif tag in ("br", "cr"): words.append("\n")
                elif tag == "tab": words.append("\t")
            line = "".join(words).strip()
            if line: yield line

    def rows(self, csv_sheet=None, title=None):
        shared = []
        if "xl/sharedStrings.xml" in self.archive.namelist():
            strings = self.xml("xl/sharedStrings.xml")
            shared = ["".join(t.text or "" for t in item.iter("{*}t")) for item in strings.iter("{*}si")]
        for i, name, sheet in self.parts("xl", "workbook", "sheet", title=title or csv_sheet):
            if sheet.tag.rsplit("}", 1)[-1] != "worksheet": continue
            heading = f"[Sheet {name or i}]\n"
            for row in sheet.iter("{*}row"):
                cells, length = [], 0
                for cell in row.findall("{*}c"):
                    kind = cell.get("t")
                    value = cell.findtext("{*}v", "")
                    if kind == "inlineStr": value = "".join(t.text or "" for t in cell.iter("{*}t"))
                    elif kind == "s" and value:
                        if not value.isdecimal(): raise ValueError("Invalid shared string.")
                        value = shared[int(value)]
                    elif kind == "b": value = "TRUE" if value == "1" else "FALSE"
                    formula = cell.findtext("{*}f")
                    if formula and (csv_sheet is None or not value):
                        value = "=" + formula + (f" ({value})" if value else "")
                    if not value: continue
                    length += len(value)
                    if length > MAX_CHARS: raise ValueError("This row has too much text.")
                    ref = cell.get("r", "")
                    if csv_sheet is None:
                        cells.append(f"{ref}: {value}")
                    else:
                        column = 0
                        match = re.match("[A-Z]+", ref)
                        for letter in match[0] if match else "":
                            column = column * 26 + ord(letter) - 64
                            if column > 100: raise ValueError("At most 100 columns can be analyzed.")
                        cells.extend([""] * (column - len(cells) - 1))
                        cells.append(value)
                if cells and csv_sheet is not None:
                    stream = StringIO()
                    csv.writer(stream, lineterminator="\n").writerow(cells)
                    yield stream.getvalue().rstrip("\n")
                elif cells:
                    yield heading + "\t".join(cells)
                    heading = ""

            if csv_sheet is not None or title: return
        if csv_sheet is not None or title: raise ValueError("Worksheet not found. Use read_file to check the sheet names.")

    def lines(self, suffix, slide_number=None, sheet=None):
        if suffix == ".docx":
            yield from self.paragraphs(self.xml("word/document.xml"))
        elif suffix == ".pptx":
            for i, _, slide in self.parts("ppt", "presentation", "sldId", number=slide_number):
                text = "\n".join(self.paragraphs(slide))
                if text: yield f"[Slide {i}]\n{text}"
                if slide_number is not None: return
            if slide_number is not None: raise ValueError("Slide not found.")
        else:
            yield from self.rows(title=sheet)


def _collect(parts, *, wrap=True):
    chunks, length = [], 0
    for text in parts:
        length += len(text) + 1
        if length > MAX_CHARS: raise ValueError("This document exceeds two million extracted characters. Split it into smaller files.")
        if not wrap:
            chunks.append(text)
            continue
        # Keep long unbroken paragraphs accessible through the line-based read_file tool.
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            chunks.extend(line[i:i + 8000] for i in range(0, max(1, len(line)), 8000))
    result = "\n".join(chunks).strip()
    if not result: raise ValueError("No readable text found. Scanned pages need OCR first.")
    return result


def extract(name, data, *, csv_sheet=None, page=None, slide=None, sheet=None):
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES: raise ValueError("Unsupported document type.")
    if len(data) > MAX_BYTES: raise ValueError("The document exceeds 20 MB.")
    if suffix == ".pdf": return _collect(_pdf(data, page))
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            office = _Office(archive)
            if suffix == ".xlsx" and csv_sheet is not None:
                if not isinstance(csv_sheet, str): raise ValueError("Give a worksheet name.")
                return _collect(office.rows(csv_sheet), wrap=False)
            return _collect(office.lines(suffix, slide, sheet))
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Could not read this {suffix[1:].upper()} document. Check its format and remove any password.") from error
