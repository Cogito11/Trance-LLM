"""Tools without a window: the workspace boundary, the utilities, what runs when, and how a tool exchange is sent."""
import json
import os
import re
from pathlib import Path
import tempfile
import unittest

from gui import agent_tools, tool_session, utilities, time_tools
from unittest.mock import patch
from gui.backends.openai_stream import build_payload
from gui.storage import completed_context, is_unnamed, prompt_messages
from gui.utilities import ToolError
from gui.workspace import MAX_FOLDERS, MAX_READ_BYTES, MAX_WRITE_BYTES, Workspace, WorkspaceError, folder_for, folder_name, rename_folder

EVERY = set(agent_tools.WORKSPACE) | set(agent_tools.UTILITIES) | set(time_tools.TOOLS) | set(agent_tools.CHATS)


class WorkspaceCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="trance-tools-")
        self.addCleanup(temp.cleanup)
        self.top = Path(temp.name).resolve()
        self.base = self.top / "Workspace"
        self.ws = Workspace(self.base, "chat-0123abcd")
        self.outside = self.top / "secret.txt"
        self.outside.write_text("private")

    def make(self, path, text):
        self.ws.apply(self.ws.plan_create(path, text))


class BoundaryTests(WorkspaceCase):
    BAD = ("../secret.txt", "..\\secret.txt", "a/../../secret.txt", "/etc/passwd", "\\\\server\\share\\x", "C:\\x.txt", "c:x.txt",
           "~/x", "file.txt:stream", "nul", "CON.txt", "sub/lpt1", "trailing./x", "trailing /x", "a\x00b", "a\nb", "", "   ", ".",
           "..", "a/b/c/d/e/f/g", "x" * 200, "what?.txt", "\udcff.txt",
           "notes\u202etxt.exe", "a\u2066b", "com\u00b9.txt", "CONOUT$")

    def test_paths_that_leave_or_mislead_are_refused_for_every_operation(self):
        for bad in self.BAD:
            with self.subTest(path=bad):
                for attempt in (lambda: self.ws.read(bad), lambda: self.ws.plan_create(bad, "x"), lambda: self.ws.plan_edit(bad, "private", "y"),
                                lambda: self.ws.plan_folder(bad), lambda: self.ws.plan_rename(bad, "ok.txt"), lambda: self.ws.plan_rename("ok.txt", bad)):
                    with self.assertRaises(WorkspaceError):
                        attempt()
        self.assertEqual(self.outside.read_text(), "private")
        self.assertFalse(self.ws.root.exists(), "refused requests must not create anything")

    def test_another_chats_folder_is_out_of_reach(self):
        other = Workspace(self.base, "other-99999999")
        other.apply(other.plan_create("theirs.txt", "theirs"))
        with self.assertRaises(WorkspaceError):
            self.ws.read("../other-99999999/theirs.txt")
        self.assertEqual(self.ws.list_files(), ([], False))

    @unittest.skipIf(os.name == "nt", "symlinks need extra rights on Windows")
    def test_links_are_neither_followed_nor_listed(self):
        self.make("real.txt", "inside")
        (self.ws.root / "file-link.txt").symlink_to(self.outside)
        (self.ws.root / "folder-link").symlink_to(self.top, target_is_directory=True)
        (self.ws.root / "dangling").symlink_to(self.top / "not-there")
        os.link(self.outside, self.ws.root / "hard.txt")
        for path in ("file-link.txt", "folder-link/secret.txt", "dangling", "hard.txt"):
            with self.subTest(path=path):
                with self.assertRaises(WorkspaceError):
                    self.ws.read(path)
                with self.assertRaises(WorkspaceError):
                    self.ws.plan_edit(path, "private", "changed")
                with self.assertRaises(WorkspaceError):
                    self.ws.plan_create(path, "changed")
        with self.assertRaises(WorkspaceError):
            self.ws.plan_create("folder-link/new.txt", "x")
        self.assertEqual([name for name, _ in self.ws.list_files()[0]], ["hard.txt", "real.txt"])
        copy = Workspace(self.base, "copy-99999999")
        self.ws.copy_to(copy)
        self.assertEqual([name for name, _ in copy.list_files()[0]], ["real.txt"], "a copy must not take linked content along")
        self.assertEqual(self.outside.read_text(), "private")
        self.assertFalse((self.top / "new.txt").exists())
        self.assertFalse((self.top / "not-there").exists())

    @unittest.skipIf(os.name == "nt", "symlinks need extra rights on Windows")
    def test_a_folder_swapped_for_a_link_while_approval_waited_is_refused(self):
        self.make("site/index.html", "a")
        planned_edit = self.ws.plan_edit("site/index.html", "a", "b")
        planned_new = self.ws.plan_create("later/new.txt", "x")
        (self.ws.root / "later").symlink_to(self.top, target_is_directory=True)
        (self.ws.root / "site" / "index.html").unlink()
        (self.ws.root / "site" / "index.html").symlink_to(self.outside)
        for change in (planned_edit, planned_new):
            with self.assertRaises(WorkspaceError):
                self.ws.apply(change)
        self.assertEqual(self.outside.read_text(), "private")
        self.assertFalse((self.top / "new.txt").exists())

    @unittest.skipIf(os.name == "nt", "symlinks need extra rights on Windows")
    def test_a_chat_folder_that_is_itself_a_link_is_refused(self):
        self.base.mkdir()
        self.ws.root.symlink_to(self.top, target_is_directory=True)
        for attempt in (self.ws.list_files, lambda: self.ws.read("secret.txt"), lambda: self.ws.plan_create("x", "x")):
            with self.assertRaises(WorkspaceError):
                attempt()

    def test_folder_names_stay_tied_to_their_chat(self):
        chat = {"id": "0123abcd" * 4, "title": "My Website: v2/final"}
        self.assertEqual(folder_for(chat), "my-website-v2-final-0123abcd")
        chat["title"] = "Renamed"
        self.assertEqual(folder_for(chat), "my-website-v2-final-0123abcd")
        for tampered in ("../..", "other-99999999", "/tmp", "a/b-0123abcd", "", 5):
            chat["workspace"] = tampered
            self.assertEqual(folder_for(chat), "renamed-0123abcd", tampered)
        self.assertTrue(folder_name("New conversation", chat["id"]).startswith("chat-"))
        self.assertLessEqual(len(folder_name("é" * 200, chat["id"]).encode()), 80)


class FileTests(WorkspaceCase):
    def test_create_never_overwrites_and_edit_needs_one_exact_match(self):
        self.make("notes/a.md", "one\ntwo\ntwo\n")
        self.assertEqual(self.ws.read("./notes\\a.md"), "one\ntwo\ntwo\n")
        with self.assertRaisesRegex(WorkspaceError, "already exists"):
            self.ws.plan_create("notes/a.md", "x")
        with self.assertRaisesRegex(WorkspaceError, "2 times"):
            self.ws.plan_edit("notes/a.md", "two", "2")
        with self.assertRaisesRegex(WorkspaceError, "not found"):
            self.ws.plan_edit("notes/a.md", "three", "3")
        with self.assertRaisesRegex(WorkspaceError, "nothing would change"):
            self.ws.plan_edit("notes/a.md", "one", "one")
        change = self.ws.plan_edit("notes/a.md", "one\ntwo\n", "1\ntwo\n")
        self.assertEqual(self.ws.read("notes/a.md"), "one\ntwo\ntwo\n", "planning must not write")
        self.ws.apply(change)
        self.assertEqual(self.ws.read("notes/a.md"), "1\ntwo\ntwo\n")

    def test_a_change_is_refused_if_the_file_moved_on_while_it_waited(self):
        self.make("a.txt", "old")
        edit = self.ws.plan_edit("a.txt", "old", "new")
        create = self.ws.plan_create("b.txt", "mine")
        (self.ws.root / "a.txt").write_text("the person's own change")
        (self.ws.root / "b.txt").write_text("theirs")
        for change in (edit, create):
            with self.assertRaises(WorkspaceError):
                self.ws.apply(change)
        self.assertEqual(self.ws.read("a.txt"), "the person's own change")
        self.assertEqual(self.ws.read("b.txt"), "theirs")

    def test_line_endings_bom_and_permissions_survive_an_edit(self):
        self.ws.root.mkdir(parents=True)
        path = self.ws.root / "w.txt"
        path.write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\r\n")
        os.chmod(path, 0o640)
        self.ws.apply(self.ws.plan_edit("w.txt", "alpha\nbeta", "alpha\ngamma"))
        self.assertEqual(path.read_bytes(), b"\xef\xbb\xbfalpha\r\ngamma\r\n")
        if os.name != "nt":
            self.assertEqual(path.stat().st_mode & 0o777, 0o640)
        self.assertEqual(sorted(p.name for p in self.ws.root.iterdir()), ["w.txt"])

    def test_binary_and_oversized_files_are_refused(self):
        self.ws.root.mkdir(parents=True)
        (self.ws.root / "bin").write_bytes(b"a\0b")
        (self.ws.root / "latin").write_bytes(b"\xff\xfe")
        (self.ws.root / "big").write_bytes(b"a" * (MAX_READ_BYTES + 1))
        for name in ("bin", "latin", "big", "missing"):
            with self.assertRaises(WorkspaceError):
                self.ws.read(name)
        with self.assertRaises(WorkspaceError):
            self.ws.plan_create("huge", "a" * (MAX_WRITE_BYTES + 1))

    def test_copy_gives_a_second_chat_its_own_files(self):
        self.make("site/index.html", "<h1>")
        other = Workspace(self.base, "copy-99999999")
        self.ws.copy_to(other)
        other.apply(other.plan_edit("site/index.html", "<h1>", "<h2>"))
        self.assertEqual(self.ws.read("site/index.html"), "<h1>")
        self.assertEqual(other.read("site/index.html"), "<h2>")


class OrganizeTests(WorkspaceCase):
    def test_search_covers_names_and_contents_and_skips_what_it_cannot_read(self):
        self.make("notes/Plan.md", "alpha\nBuy MILK today\n" + "x" * 500 + "milk")
        self.make("milk.txt", "nothing")
        (self.ws.root / "bin").write_bytes(b"milk\0")
        if os.name != "nt":
            (self.ws.root / "link.txt").symlink_to(self.outside)
            os.link(self.outside, self.ws.root / "hard.txt")
        def search(query, **args):
            return agent_tools.prepare("search", json.dumps(dict(query=query, **args)), {"search"}, lambda: self.ws)

        found = search("milk").result.splitlines()
        self.assertEqual([line.split(": ")[0] for line in found[1:4]], ["milk.txt (file name)", "notes/Plan.md:2", "notes/Plan.md:3"])
        self.assertLess(len(found[3]), 240)
        self.assertIn("No matches", search("private").result)
        self.assertNotIn("MILK", search("milk", case_sensitive=True).result)
        self.make("many.txt", "milk\n" * 500)
        found = search("milk").result
        self.assertIn("offset=60", found)
        self.assertIn("503 matches", found)
        self.assertEqual(search("  ").status, "error")

    def test_folders_are_listed_and_copied_even_when_empty(self):
        self.ws.apply(self.ws.plan_folder("a/b"))
        self.make("c/d.txt", "x")
        self.assertEqual(self.ws.scan()[1], ["a", "c", "a/b"])
        listing = agent_tools.prepare("list_files", "{}", EVERY, lambda: self.ws).result
        self.assertEqual(listing, "c/d.txt (1 bytes)\na/b/ (empty folder)")
        other = Workspace(self.base, "copy-99999999")
        self.ws.copy_to(other)
        self.assertTrue((other.root / "a" / "b").is_dir())
        for taken in ("a", "c/d.txt", "c/d.txt/e"):
            with self.assertRaises(WorkspaceError):
                self.ws.plan_folder(taken)
        for n in range(MAX_FOLDERS - 3):
            (self.ws.root / f"f{n}").mkdir()
        with self.assertRaisesRegex(WorkspaceError, "folders"):
            self.ws.plan_folder("one-more")

    def test_renaming_moves_a_file_but_never_onto_another(self):
        self.make("a.txt", "A")
        self.make("b.txt", "B")
        for old, new in (("a.txt", "b.txt"), ("a.txt", "a.txt"), ("missing", "c"), ("a.txt", "b.txt/c")):
            with self.subTest(old=old, new=new), self.assertRaises(WorkspaceError):
                self.ws.plan_rename(old, new)
        waiting = self.ws.plan_rename("a.txt", "sub/c.txt")
        self.make("sub/c.txt", "came first")
        with self.assertRaisesRegex(WorkspaceError, "already exists"):
            self.ws.apply(waiting)
        self.assertEqual((self.ws.read("a.txt"), self.ws.read("sub/c.txt")), ("A", "came first"))
        self.ws.apply(self.ws.plan_rename("a.txt", "deep/er/A.txt"))
        self.ws.apply(self.ws.plan_rename("deep/er/A.txt", "deep/er/a.txt"))            # only the capitals change
        self.assertEqual(self.ws.read("deep/er/a.txt"), "A")
        with self.assertRaisesRegex(WorkspaceError, "Only files"):
            self.ws.plan_rename("deep", "shallow")

    @unittest.skipIf(os.name == "nt", "symlinks need extra rights on Windows")
    def test_links_cannot_be_renamed_or_used_as_a_destination(self):
        self.make("a.txt", "A")
        (self.ws.root / "out").symlink_to(self.top, target_is_directory=True)
        (self.ws.root / "link.txt").symlink_to(self.outside)
        os.link(self.outside, self.ws.root / "hard.txt")
        for old, new in (("a.txt", "out/a.txt"), ("out/secret.txt", "got.txt"), ("link.txt", "got.txt"), ("hard.txt", "got.txt"), ("a.txt", "link.txt")):
            with self.subTest(old=old, new=new), self.assertRaises(WorkspaceError):
                self.ws.plan_rename(old, new)
        with self.assertRaises(WorkspaceError):
            self.ws.plan_folder("out/new")
        self.assertEqual(self.outside.read_text(), "private")
        self.assertFalse((self.top / "a.txt").exists())

    def test_the_chat_folder_follows_the_title_and_keeps_the_id(self):
        chat = {"id": "0123abcd" * 4, "title": "Old name"}
        rename_folder(self.base, chat, "New name")                                    # no folder yet: only the name changes
        self.assertEqual(chat["workspace"], "new-name-0123abcd")
        ws = Workspace(self.base, chat["workspace"])
        ws.apply(ws.plan_create("keep.txt", "k"))
        chat["title"] = "New name"
        rename_folder(self.base, chat, "../../Escape\\ attempt")
        self.assertEqual(chat["workspace"], "escape-attempt-0123abcd")
        self.assertEqual((self.base / chat["workspace"] / "keep.txt").read_text(), "k")
        (self.base / "other-0123abcd").mkdir()
        with self.assertRaises(WorkspaceError):
            rename_folder(self.base, chat, "Other")
        self.assertEqual(chat["workspace"], "escape-attempt-0123abcd")

    def test_which_chats_still_need_a_name(self):
        asked = [{"role": "user", "content": "How do   I make bread at home, the slow way with a starter?"}]
        auto = " ".join(asked[0]["content"].split())[:45]
        for title in ("New conversation", "Temporary chat", "Picture chat", auto, auto + " (copy)", auto + " (branch 2)"):
            self.assertTrue(is_unnamed({"title": title, "messages": asked}), title)
        self.assertFalse(is_unnamed({"title": "Bread", "messages": asked}))
        self.assertFalse(is_unnamed({"title": auto, "named": True, "messages": asked}))

    def test_titles_from_a_model_are_tidied(self):
        self.assertEqual(agent_tools.clean_title('  "Trip\n to\u202e Kyoto"  '), "Trip to Kyoto")
        self.assertEqual(len(agent_tools.clean_title("x" * 500)), agent_tools.TITLE_CHARS)
        for bad in ("", '""', None, "\x00\x01"):
            with self.assertRaises(ToolError):
                agent_tools.clean_title(bad)


class RunTests(WorkspaceCase):
    def run_tool(self, name, arguments, enabled=EVERY):
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
        return agent_tools.prepare(name, raw, enabled, lambda: self.ws)

    def test_only_switched_on_tools_run_and_are_offered(self):
        self.assertEqual(agent_tools.definitions(set()), [])
        self.make("a.txt", "hello")
        for name in EVERY:
            outcome = self.run_tool(name, {"path": "a.txt", "content": "x", "expression": "1"}, enabled=set())
            self.assertEqual(outcome.status, "error", name)
            self.assertIn("not turned on", outcome.result)
            self.assertEqual([d["function"]["name"] for d in agent_tools.definitions({name})], [name])
        self.assertEqual(self.run_tool("delete_file", {"path": "a.txt"}).status, "error")

    def test_utilities_open_files_only_when_reading_is_on(self):
        self.make("data.csv", "item,cost\nrent,1000\nfood,200\n")
        for name in agent_tools.TAKES_TEXT:
            args = {"path": "data.csv", "query": "rent"}
            without = agent_tools.definitions({name})[0]["function"]["parameters"]
            self.assertNotIn("path", without["properties"], name)
            self.assertIn("text", without["required"], name)
            denied = self.run_tool(name, args, enabled={name})
            self.assertIn("turned off", denied.result)
            self.assertNotIn("1000", denied.result)
            self.assertIn("path", agent_tools.definitions({name, "read_file"})[-1]["function"]["parameters"]["properties"])
        self.assertIn("sum 1200", self.run_tool("analyze_csv", {"path": "data.csv"}).result)
        self.assertIn("1 match", self.run_tool("search", {"path": "data.csv", "query": "rent"}).result)

    def test_search_supplied_text_never_opens_a_workspace(self):
        def search(**args):
            opener = self.fail
            return agent_tools.prepare("search", json.dumps(args), {"search"}, opener)

        sample = "Cat cat\ndog\ncatalog"
        found = search(text=sample, query="cat", context_lines=1)
        self.assertIn("3 matches", found.result)
        self.assertIn("Line 3: catalog", found.result)
        self.assertIn("2 | dog", found.result)
        self.assertIn("1 match ", search(text=sample, query="Cat", case_sensitive=True).result)
        self.assertIn("No matches", search(text=sample, query="(a+)+$").result)
        self.assertEqual(search(text=sample, path="x", query="Cat").status, "error")

    def test_search_scope_names_filters_context_and_scan_budget(self):
        self.make("a/cat.md", "start\nCAT cat\nfinish")
        self.make("a/deep/b.txt", "cat")
        self.make("other.txt", "cat")
        query = dict(query="cat", path="a", extensions=[".MD"])
        result = self.run_tool("search", query).result
        self.assertIn("3 matches", result)
        self.assertIn("a/cat.md:2: CAT cat", result)
        self.assertNotIn("finish", result)
        self.assertNotIn(".txt", result)
        self.assertNotIn("CAT cat", self.run_tool("search", dict(query, names_only=True)).result)
        scoped = dict(query="cat", path="a/cat.md", context_lines=1)
        self.assertEqual(self.run_tool("search", scoped, {"search"}).status, "error")
        result = self.run_tool("search", scoped).result
        self.assertIn("2 matches", result)
        self.assertIn("3 | finish", result)
        for path in ("../", "a/../../", str(self.outside), "missing"):
            self.assertEqual(self.run_tool("search", dict(query="private", path=path)).status, "error")
            self.assertEqual(self.run_tool("list_files", dict(path=path)).status, "error")
        with patch("gui.workspace_queries.MAX_SEARCH_BYTES", 4):
            first = self.run_tool("search", {"query":"cat", "extensions":["txt"]}).result
            self.assertIn("file_offset=1", first)
            second = self.run_tool("search", {"query":"cat", "extensions":["txt"], "file_offset":1}).result
            self.assertIn("a/deep/b.txt", second)
            self.assertNotIn("other.txt", second)

    def test_listing_depth_and_continuations_do_not_drop_rows(self):
        self.make("src/one.py", "one")
        self.make("src/inner/second.py", "two")
        self.make("src/file.txt", "text")
        self.make("outside.py", "x")
        first = self.run_tool("list_files", {"path":"src", "depth":1}).result
        self.assertIn("src/inner/", first)
        self.assertNotIn("second.py", first)
        args = dict(path="src", extensions=["py"], limit=1)
        first = self.run_tool("list_files", args).result
        self.assertIn("offset=1", first)
        second = self.run_tool("list_files", dict(args, offset=1)).result
        self.assertIn("src/inner/second.py", second)
        self.assertNotIn("outside.py", first + second)
        self.assertNotIn(".txt", first + second)
        long = "hit " + "x"*220
        args = dict(query="hit", text="\n".join([long]*95), context_lines=2)
        numbers = []
        for _ in range(20):
            body = self.run_tool("search", args).result
            self.assertLessEqual(len(body), agent_tools.RESULT_CHARS)
            numbers.extend(map(int,re.findall(r"Line (\d+):", body)))
            more = re.search(r"offset=(\d+)", body)
            if not more: break
            args["offset"] = int(more[1])
        self.assertEqual(numbers, list(range(1,96)))

    def test_pages_across_the_scan_file_limit(self):
        for name in ("one", "two", "three"): self.make(name, "hay")
        with patch("gui.workspace.MAX_FILES", 2):
            first = self.run_tool("list_files", {}).result
            self.assertIn("offset=2", first)
            self.assertNotIn("two (", first)
            second = self.run_tool("list_files", {"offset":2}).result
            self.assertEqual(second, "two (3 bytes)")
            first = self.run_tool("search", {"query":"hay"}).result
            self.assertIn("file_offset=2", first)
            second = self.run_tool("search", {"query":"hay", "file_offset":2}).result
            self.assertIn("two:1: hay", second)
            self.assertNotIn("one:", second)

    def test_read_resumes_in_the_middle_of_a_unicode_line(self):
        content = "abcdefgh🐈" * 3000
        self.make("long.md", "before\n" + content + "\nafter")
        args = dict(path="long.md", start_line=2, end_line=2)
        chunks = []
        for _ in range(4):
            page = self.run_tool("read_file", args).result
            chunks.append(page.split("\n[Continue")[0])
            more = re.search(r"start_column=(\d+)", page)
            if not more: break
            args["start_column"] = int(more[1])
        self.assertEqual("".join(chunks), content)
        self.assertEqual(self.run_tool("read_file", {"path":"long.md","start_line":3}).result, "after")
        for bad in ({"start_line":0}, {"end_line":1,"start_line":2}, {"start_column":-1}, {"max_chars":0}):
            self.assertEqual(self.run_tool("read_file", dict(path="long.md", **bad)).status, "error")

    def test_edit_batch_uses_original_spans_and_preserves_unedited_bytes(self):
        self.ws.root.mkdir(parents=True)
        path = self.ws.root / "a.txt"
        path.write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\ngamma\r\n")
        pair = lambda old, new: {"old_text":old, "new_text":new}
        args = {"path":"a.txt", "edits":[pair("gamma", "alpha"), pair("alpha", "gamma")]}
        change = self.run_tool("edit_file", args).change
        self.assertEqual(change.after, b"\xef\xbb\xbfgamma\r\nbeta\nalpha\r\n")
        for invalid in ([], [pair("alpha", "z"),pair("missing", "a")], [pair("alpha", "z"),pair("pha","k")],
                        [pair("beta", "x"),pair("x","a")], [pair("beta","y")]*33, [None]):
            self.assertEqual(self.run_tool("edit_file", dict(args, edits=invalid)).status, "error")
        self.assertEqual(self.run_tool("edit_file", dict(args, old_text="a")).status, "error")
        self.assertEqual(path.read_bytes(), change.before)
        self.ws.apply(change)
        self.assertEqual(path.read_bytes(), change.after)

    def test_new_schemas_and_old_selections(self):
        names = {d["function"]["name"]: d["function"]["parameters"] for d in agent_tools.definitions(EVERY)}
        self.assertEqual(set(names) & {"search","search_text","search_files"}, {"search"})
        self.assertEqual(agent_tools.migrated_keys(["search_files","search_text"]), ["search"])
        self.assertEqual(agent_tools.migrated_keys(["search_text"]), [])
        self.assertIn("edits", names["edit_file"]["required"])
        for name in agent_tools.TAKES_TEXT:
            self.assertIn("oneOf", names[name])
            self.assertEqual(self.run_tool(name, {"path":"x", "text":"y"}).status, "error")
        self.assertIn("other_date", self.run_tool("date_math", {"date":"today", "operation":"difference"}).result)

    def test_writes_wait_for_approval(self):
        outcome = self.run_tool("create_file", {"path": "x.md", "content": "hi"})
        self.assertEqual((outcome.status, outcome.change.path), ("approval", "x.md"))
        self.assertFalse((self.ws.root / "x.md").exists())
        self.assertEqual(agent_tools.apply(outcome.change, self.ws).status, "ok")
        self.assertEqual(self.ws.read("x.md"), "hi")

    def test_long_files_are_read_in_parts(self):
        lines = [f"line {n} " + "x" * 90 for n in range(1, 401)]
        self.make("long.txt", "\n".join(lines))
        first = self.run_tool("read_file", {"path": "long.txt"}).result
        next_line = int(first.rsplit("start_line=", 1)[1].split()[0])
        self.assertLess(len(first), agent_tools.READ_CHARS + 200)
        self.assertIn(lines[next_line - 1], self.run_tool("read_file", {"path": "long.txt", "start_line": next_line}).result)

    def test_bad_arguments_become_answers_not_crashes(self):
        junk = ["", "[", "[1]", "null", '"x"', "{}", '{"path": 3}', '{"path": null}', '{"expression": {}}', '{"value": [], "from_unit": 1}',
                '{"operation": "add", "date": 5}', '{"minimum": "a", "maximum": {}}', '{"text": 5, "query": 6}', "[" * 100000,
                '{"text": "a,b\\n1,2", "group_by": 7}', '{"title": {}}', '{"path": "a", "new_path": 3}', '{"query": []}', '{"path": "a", "content": 4}', '{"count": 1e999, "minimum": 1, "maximum": 2}']
        for name in EVERY:
            for raw in junk:
                with self.subTest(tool=name, raw=raw[:40]):
                    outcome = self.run_tool(name, raw)
                    self.assertIn(outcome.status, ("ok", "error", "approval", "chat"))
                    self.assertNotIn("could not run", outcome.result)


class ClockTests(unittest.TestCase):
    def test_clock_ownership_and_stopwatch(self):
        clocks = time_tools.Clocks()
        chat = {"id": "one"}
        other = {"id": "two"}
        def watch(action):
            return time_tools.request("stopwatch", {"action": action, "id": 1})
        with patch("gui.time_tools.time.monotonic", return_value=5) as now:
            clocks.apply(watch("start"), chat)
            now.return_value = 13.25
            clocks.apply(watch("pause"), chat)
            now.return_value = 100
            self.assertIn("8.25 seconds", clocks.apply(watch("read"), chat)[1])
            self.assertRaises(ToolError, clocks.apply, watch("resume"), other)
            self.assertRaises(ToolError, clocks.apply, time_tools.request("manage_timers", {"action": "cancel", "id": 1}), other)
            clocks.apply(watch("resume"), chat)
            now.return_value = 103
            self.assertIn("11.25 seconds", clocks.apply(watch("read"), chat)[1])
            clocks.apply(watch("reset"), chat)
            self.assertEqual(clocks.items[1].seconds(), 0)
            clocks.apply(watch("stop"), chat)
            self.assertFalse(clocks.items)

    def test_alarm_time_rolls_to_tomorrow_and_invalid_requests_are_rejected(self):
        from datetime import datetime
        with patch("gui.time_tools.time.time", return_value=datetime(2026, 1, 1, 15).timestamp()):
            alarm = time_tools.request("set_alarm", {"at": "14:30"})
            self.assertEqual(alarm.at, datetime(2026, 1, 2, 14, 30).timestamp())
            tomorrow = time_tools.request("schedule_task", {"prompt": "Check in", "at": "tomorrow 18:00"})
            self.assertEqual(tomorrow.at, datetime(2026, 1, 2, 18).timestamp())
            self.assertIn("18:00", tomorrow.when())
            self.assertEqual(time_tools.request("set_alarm", {"at": "today 18:00"}).at, datetime(2026, 1, 1, 18).timestamp())
            for name, args in [("set_alarm", {"at": "2025-12-01T08:00"}), ("set_alarm", {"at": "29:00"}),
                               ("set_alarm", {"at": "today 14:30"}),
                               ("schedule_task", {"prompt": "test", "at": "08:00", "repeat": "custom"}),
                               ("set_timer", {"seconds": True}), ("set_timer", {"seconds": -5}),
                               ("schedule_task", {"prompt": "test", "seconds": 60, "at": "15:05"}),
                               ("schedule_task", {"seconds": 10})]:
                with self.assertRaises(ToolError): time_tools.request(name, args)


class UtilityTests(unittest.TestCase):
    def test_calculator(self):
        for expression, expected in {"2+3*4": "14", "(1+2)^2": "9", "0.1+0.2": "0.3", "sqrt(16) + factorial(5)": "124",
                                     "7 // 2 + 7 % 2": "4", "-2 ** 2": "-4", "1234567*7654321": "9449772114007"}.items():
            self.assertEqual(utilities.calculate(expression).rsplit(" = ", 1)[1], expected, expression)
        for bad in ("__import__('os')", "().__class__", "open('x')", "x+1", "1/0", "9**9**9", "10**10**10", "factorial(10**9)",
                    "comb(10**8, 5)", "round(1, -10**9)", "[1]*10**9", "'a'*3", "(-8)**(1/3)", "1,000+1", "lambda: 1", "True + 1", "1" * 600):
            with self.assertRaises(ToolError, msg=bad):
                utilities.calculate(bad)

    def test_unit_converter(self):
        for args, expected in ((("100", "km", "miles"), "62.13711922 mi"), ((32, "F", "celsius"), "0 c"), ((100, "°C", "K"), "373.15 k"),
                               ((1, "GiB", "MB"), "1073.741824 mb"), ((8, "Mb", "MB"), "1 mb"), ((2, "pounds", "kg"), "0.90718474 kg"),
                               ((3, "feet", "inches"), "36 in"), ((1, "square meter", "ft^2"), "10.76391042 ft2"),
                               ((100, "km per hour", "m/s"), "27.77777778 m/s"), ((1, "gallon", "liters"), "3.785411784 l (US measure)")):
            self.assertTrue(utilities.convert_units(*args).endswith(expected), (args, utilities.convert_units(*args)))
        with self.assertRaisesRegex(ToolError, "length"):
            utilities.convert_units(1, "km", "kg")
        with self.assertRaises(ToolError):
            utilities.convert_units(1, "parsec", "m")

    def test_date_arithmetic(self):
        self.assertIn("2026-02-28", utilities.date_math("add", "2026-01-31", months=1))
        self.assertIn("Friday, 2027-01-01", utilities.date_math("add", "2026-12-23", weeks=1, days=2))
        self.assertIn("2026-12-22", utilities.date_math("add", "2026-12-23", days=-1))
        difference = utilities.date_math("difference", "2026-01-15", "2026-12-23")
        self.assertIn("342 days", difference)
        self.assertIn("11 months, 8 days", difference)
        self.assertIn("-342 days", utilities.date_math("difference", "2026-12-23", "2026-01-15"))
        self.assertIn("Wednesday", utilities.date_math("info", "2026-12-23"))
        for bad in (("add", "9999-12-31", None), ("difference", "soon", "today"), ("jump", "today", None)):
            with self.assertRaises(ToolError):
                utilities.date_math(*bad, days=5)

    def test_random_numbers(self):
        values = [int(v) for v in utilities.random_number(1, 6, count=200).split(", ")]
        self.assertEqual(set(values), set(range(1, 7)))
        self.assertEqual(sorted(int(v) for v in utilities.random_number(1, 5, 5, True).split(", ")), [1, 2, 3, 4, 5])
        self.assertEqual(len(set(utilities.random_number(0, 10**12, 50, True).split(", "))), 50)
        self.assertRegex(utilities.random_number(0, 1, decimals=3), r"^[01]\.\d{3}$")
        for bad in ((5, 1), (1, 3, 9, True), (0, 1, 10**9)):
            with self.assertRaises(ToolError):
                utilities.random_number(*bad)

    def test_text_tools(self):
        counted = utilities.count_text("Hello there. It's 3.5 km!\n\nNew paragraph")
        for expected in ("Words: 7", "Sentences: 3", "Paragraphs: 2", "Lines: 3"):
            self.assertIn(expected, counted)
        self.assertIn('"a": 1', utilities.format_json('{"a":1}'))
        self.assertIn('{"a":1}', utilities.format_json('{ "a" : 1 }', 0))
        for bad in ('{"a":1,}', '{"a":1,"a":2}', "NaN", "{'a': 1}"):
            with self.assertRaises(ToolError):
                utilities.format_json(bad)
    def test_csv(self):
        out = utilities.analyze_csv('month;cost;tag\nJan;"$1,200.50";home\nFeb;800;home\nMar;;car', "tag")
        for expected in ("3 data rows, 3 columns", "cost: numbers, sum 2000.5", "1 empty", "home: 2 rows, cost sum 2000.5", "car: 1 rows, cost sum 0"):
            self.assertIn(expected, out)
        with self.assertRaisesRegex(ToolError, "no column"):
            utilities.analyze_csv("a,b\n1,2", "c")
        with self.assertRaises(ToolError):
            utilities.analyze_csv("only a header")


class HistoryTests(unittest.TestCase):
    def test_first_token_and_prompt_times_refer_to_the_first_round(self):
        session = tool_session.ToolSession([], {}, [], set())
        first = {"first_token_seconds": 2.1, "prompt_seconds": 2.0, "evaluated_tokens": 4000}
        last = {"first_token_seconds": 0.25, "prompt_seconds": 0.2, "evaluated_tokens": 140}
        session.count(first)
        session.begin_round([{"name": "test"}], 0)
        session.count(last)
        totals = session.totals(last)
        self.assertEqual({k: totals[k] for k in first}, first)

    def record(self, at, round_=1, **extra):
        return {"id": f"id{at}{round_}", "name": "read_file", "arguments": '{"path": "a"}', "result": "R" * 5000, "status": "ok",
                "at": at, "round": round_, **extra}

    def test_earlier_tool_use_is_replayed_in_order_or_left_out(self):
        messages = [{"role": "user", "content": "go"},
                    {"role": "assistant", "content": "Looking.\n\nAll done.", "status": "complete", "tools": [self.record(8)]}]
        prompt = prompt_messages(messages, "next")
        sent = tool_session.expand_history(prompt, replay=True)
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(sent[1]["content"], "Looking.")
        self.assertEqual(sent[1]["tool_calls"][0]["id"], sent[2]["tool_call_id"])
        self.assertLess(len(sent[2]["content"]), tool_session.HISTORY_CHARS + 100)
        self.assertEqual(sent[3]["content"], "All done.")
        plain = tool_session.expand_history(prompt, replay=False)
        self.assertEqual(plain, [{"role": "user", "content": "go"}, {"role": "assistant", "content": "Looking.\n\nAll done."},
                                 {"role": "user", "content": "next"}])

    def test_a_reply_that_only_used_tools_stays_in_history(self):
        messages = [{"role": "user", "content": "make it"}, {"role": "assistant", "content": "", "status": "complete", "tools": [self.record(0)]}]
        self.assertEqual([t["role"] for t in completed_context(messages)], ["user", "assistant"])
        plain = tool_session.expand_history(prompt_messages(messages, "thanks"), replay=False)
        self.assertEqual(plain[1], {"role": "assistant", "content": "(Used tools.)"})

    def test_offsets_follow_when_neighbouring_replies_are_joined(self):
        messages = [{"role": "user", "content": "q"},
                    {"role": "assistant", "content": "first", "status": "complete", "tools": [self.record(5)]},
                    {"role": "assistant", "content": "second reply", "status": "complete", "tools": [self.record(6)]}]
        sent = tool_session.expand_history(completed_context(messages), replay=True)
        self.assertEqual([m.get("content") for m in sent if m["role"] == "assistant"], ["first", "second", "reply"])

    def test_calls_made_together_are_sent_one_to_a_message(self):
        sent = tool_session.call_message("Both.", [self.record(0), self.record(1)], reasoning="why")
        self.assertEqual([m["role"] for m in sent], ["assistant", "tool", "assistant", "tool"])
        self.assertEqual([len(m["tool_calls"]) for m in sent[::2]], [1, 1])
        self.assertEqual((sent[0]["content"], sent[0]["reasoning_content"], sent[2]["content"]), ("Both.", "why", ""))
        self.assertEqual([m["tool_call_id"] for m in sent[1::2]], [m["tool_calls"][0]["id"] for m in sent[::2]])

    def test_broken_arguments_are_replayed_as_an_empty_object(self):
        sent = tool_session.call_message("", [self.record(0, arguments='{"path": ')])
        self.assertEqual(sent[0]["tool_calls"][0]["function"]["arguments"], "{}")

    def test_payload_carries_tools_only_when_offered(self):
        self.assertNotIn("tools", build_payload("m", [], {"temperature": 1}))
        payload = build_payload("m", [], {"tools": agent_tools.definitions({"calculate"}), "tool_choice": "none"})
        self.assertEqual((payload["tools"][0]["function"]["name"], payload["tool_choice"]), ("calculate", "none"))


if __name__ == "__main__":
    unittest.main()
