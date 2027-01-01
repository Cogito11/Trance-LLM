"""Real in-memory formats, workspace containment, source previews and prompt copies."""
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PySide6.QtWidgets import QApplication

from gui import agent_tools, document_formats, document_writer, documents
from gui.approval_prompt import change_preview
from gui.workspace import Workspace, WorkspaceError


class DocumentToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.base = self.enterContext(tempfile.TemporaryDirectory())
        self.ws = Workspace(self.base, "chat")

    def tool(self, name, **kwargs):
        return agent_tools.prepare(name, json.dumps(kwargs), {name}, lambda: self.ws)

    def test_formats_round_trip_and_require_approval(self):
        cases = [("notes.docx", "# Title\nHello café\n- Test", "Hello café"),
                 ("slides.pptx", "Title\nHello café\n---\nNext\n- Test", "[Slide 2]"),
                 ("table.xlsx", "Product,Price\nHello café,4\nTool,=2+2", "B2: 4"),
                 ("print.PDF", "# Title\nHello café\n- Test", "[Page 1]")]
        for path, content, expected in cases:
            with self.subTest(path=path):
                proposal = self.tool("create_document", path=path, content=content)
                self.assertEqual(proposal.status, "approval", proposal.result)
                self.assertEqual(change_preview(proposal.change), content)
                self.assertFalse(self.ws.has_file(path))
                self.ws.apply(proposal.change)
                read = self.tool("read_file", path=path)
                self.assertEqual(read.status, "ok", read.result)
                self.assertIn(expected, read.result)
                self.assertIn("Hello café", read.result)
                attachment = documents.load_document(self.ws.root / path)
                self.assertEqual(attachment["data"], proposal.change.after)
                self.assertEqual(attachment["text"], read.result)
                self.assertEqual(self.tool("create_document", path=path, content="new").status, "error")
                self.assertEqual(self.tool("edit_file", path=path, old_text="Title", new_text="new").status, "error")
        matches = self.tool("search", query="café").result
        for path, *_ in cases: self.assertIn(path, matches)
        with ZipFile(self.ws.root / "table.xlsx") as archive:
            self.assertNotIn(b"<f>", archive.read("xl/worksheets/sheet1.xml"))
            self.assertIn(b"=2+2", archive.read("xl/sharedStrings.xml"))

    def test_missing_pdf_font_is_reported_before_writing_an_unreadable_file(self):
        with patch("PySide6.QtGui.QFontInfo") as info:
            info.return_value.family.return_value = ""
            with self.assertRaisesRegex(WorkspaceError, "font for PDF text"):
                self.ws.plan_document("report.pdf", "TranceLLM\nTest")
        self.assertFalse(self.ws.has_file("report.pdf"))

    def test_targeted_document_reads(self):
        for path, body, selector, target in (
            ("deck.pptx", "Intro\nFirst\n---\nResults\nLast", {"slide":2}, "Last"),
            ("book.xlsx", "Product,Price\nBeans,12", {"sheet":"Data"}, "Beans"),
            ("guide.pdf", "Hello world", {"page":1}, "Hello"),
        ):
            self.ws.apply(self.ws.plan_document(path, body))
            result = self.tool("read_file", path=path, **selector)
            self.assertEqual(result.status, "ok", result.result)
            self.assertIn(target, result.result)
            self.assertNotIn("First", result.result)
            invalid = {key:"Missing" if key == "sheet" else 200 for key in selector}
            self.assertEqual(self.tool("read_file", path=path, **invalid).status, "error")
        self.assertEqual(self.tool("read_file", path="deck.pptx", page=1).status, "error")

    def test_excel_analysis_respects_read_permissions_and_sheet_selection(self):
        self.ws.apply(self.ws.plan_document("data.xlsx", "Item,Cost\nTea,10\nCoffee,12"))
        args = {"path": "data.xlsx", "sheet": "Data"}
        self.assertEqual(self.tool("analyze_csv", **args).status, "error")
        result = agent_tools.prepare("analyze_csv", json.dumps(args), {"analyze_csv", "read_file"}, lambda: self.ws)
        self.assertIn("sum 22", result.result)
        with self.assertRaisesRegex(WorkspaceError, "Worksheet not found"):
            self.ws.read("data.xlsx", csv_sheet="Missing")

    def test_content_is_plain_and_file_changes_cannot_replace_or_escape(self):
        for path in ("../report.docx", "book.xls", "unknown", "/slides.pptx"):
            self.assertEqual(self.tool("create_document", path=path, content="hello").status, "error")
        self.assertEqual(self.tool("create_file", path="report.pdf", content="hello").status, "error")
        self.assertEqual(self.tool("create_document", path="empty.pdf", content=" ").status, "error")
        proposal = self.ws.plan_document("report.docx", "Safe text")
        self.ws.root.mkdir()
        (self.ws.root / "report.docx").write_bytes(b"newer")
        with self.assertRaises(WorkspaceError): self.ws.apply(proposal)
        self.assertEqual((self.ws.root / "report.docx").read_bytes(), b"newer")

    def test_malformed_oversized_and_entity_documents_are_rejected(self):
        for suffix in document_formats.SUFFIXES:
            with self.assertRaises(ValueError): document_formats.extract("bad" + suffix, b"bad")
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("word/document.xml", '<!DOCTYPE test [<!ENTITY secret "anything">]><p><t>&secret;</t></p>')
        with self.assertRaisesRegex(ValueError, "DTD"): document_formats.extract("a.docx", data.getvalue())
        with patch.object(document_formats, "MAX_XML", 20), self.assertRaisesRegex(ValueError, "complex"):
            document_formats.extract("a.docx", data.getvalue())

    def test_long_paragraph_can_be_read_in_full(self):
        content = "abc " * 4500 + "the end"
        self.ws.apply(self.ws.plan_document("long.docx", content))
        first = self.tool("read_file", path="long.docx").result
        self.assertIn("start_line=2", first)
        self.assertIn("the end", self.tool("read_file", path="long.docx", start_line=2).result)

    def test_invalid_presentations_and_overlong_cells_are_rejected(self):
        for name, body in (("a.pptx", "Title\n---\n"), ("b.xlsx", "Name\n" + "x" * 33000)):
            with self.assertRaises(ValueError): document_writer.create(name, body)
