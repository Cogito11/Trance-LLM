"""The Hugging Face client (gui/huggingface.py), tested against a local fake server: no internet needed."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

from gui import huggingface as hub
from tests.fake_hub import FakeHub

F = hub.RepoFile
DATA = bytes(range(256)) * 4096            # 1 MiB of recognisable bytes


class NamingTests(unittest.TestCase):
    def test_quantization_is_read_from_the_file_name(self):
        for name, want in [("Qwen3-8B-Q4_K_M.gguf", "Q4_K_M"), ("model.Q8_0.gguf", "Q8_0"), ("x-IQ3_XS.gguf", "IQ3_XS"),
                           ("llama-f16.gguf", "F16"), ("m-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"), ("plain.gguf", ""), ("q-quest.gguf", "")]:
            self.assertEqual(hub.quantization(name), want, name)

    def test_repo_ids_and_paths_are_validated(self):
        self.assertTrue(hub.valid_repo_id("Qwen/Qwen3-8B-GGUF"))
        for bad in ("", "noslash", "a/b/c", "../x/y", "a/..", "a b/c", "a/b?x=1"):
            self.assertFalse(hub.valid_repo_id(bad), bad)
        for bad in ("../evil.gguf", "/abs.gguf", "a/../../b.gguf", "a\\b.gguf", "a//b.gguf", "", "a/./b.gguf"):
            with self.assertRaises(hub.HubError, msg=bad): hub.safe_relative(bad)
        self.assertEqual(hub.safe_relative("Q4/model.gguf"), Path("Q4/model.gguf"))

    def test_counts_are_short(self):
        self.assertEqual([hub.format_count(n) for n in (999, 1000, 1500, 920_000, 1_840_000, 2_000_000_000)], ["999", "1K", "1.5K", "920K", "1.8M", "2B"])


class GroupingTests(unittest.TestCase):
    def test_variants_group_split_models_and_skip_what_cannot_run(self):
        files = [F("README.md", 1), F("mmproj-x-F16.gguf", 900), F("m-Q8_0.gguf", 800), F("m-Q4_K_M.gguf", 400),
                 F("big/m-Q5_K_M-00001-of-00002.gguf", 300), F("big/m-Q5_K_M-00002-of-00002.gguf", 300),
                 F("broken/m-Q2_K-00001-of-00003.gguf", 100), F("broken/m-Q2_K-00003-of-00003.gguf", 100)]
        got = hub.variants(files)
        self.assertEqual([(v.label, v.size, len(v.files)) for v in got], [("Q4_K_M", 400, 1), ("Q5_K_M", 600, 2), ("Q8_0", 800, 1)])   # smallest first
        self.assertEqual(got[1].key, "big/m-Q5_K_M-00001-of-00002.gguf")                                                                    # the first part is the one to load

    def test_a_file_without_a_recognisable_quantization_is_labelled_by_name(self):
        self.assertEqual(hub.variants([F("tiny-model.gguf", 5)])[0].label, "tiny-model")


class FakeServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.repo = "acme/Tiny-GGUF"
        self.files = {"Tiny-Q4_K_M.gguf": DATA, "Tiny-Q8_0.gguf": DATA * 2, "README.md": b"hi",
                      "split/Tiny-Q6_K-00001-of-00002.gguf": b"A" * 5000, "split/Tiny-Q6_K-00002-of-00002.gguf": b"B" * 3000}
        self.hub = FakeHub({self.repo: {"downloads": 12_000, "likes": 7, "files": self.files}, "acme/Other-GGUF": {"downloads": 5, "files": {"o-Q4_0.gguf": b"o"}},
                            "acme/gated-GGUF": {"files": {}}}).start()
        self.addCleanup(self.hub.stop); self.addCleanup(self.tmp.cleanup)

    def variant(self, label):
        return next(v for v in hub.variants(hub.list_files(self.repo, base=self.hub.base)) if v.label == label)

    def test_search_filters_sorts_and_skips_nonsense(self):
        found = hub.search("tiny", base=self.hub.base)
        self.assertEqual([(r.id, r.downloads, r.likes) for r in found], [(self.repo, 12_000, 7)])
        self.assertEqual([r.id for r in hub.search("", base=self.hub.base)], [self.repo, "acme/Other-GGUF", "acme/gated-GGUF"])        # most downloaded first
        query = self.hub.log[0][0]
        self.assertEqual(query, "/api/models")

    def test_file_listing_carries_sizes_and_checksums(self):
        listed = {f.path: f for f in hub.list_files(self.repo, base=self.hub.base)}
        self.assertEqual(listed["Tiny-Q4_K_M.gguf"].size, len(DATA))
        self.assertEqual(listed["Tiny-Q4_K_M.gguf"].sha256, hashlib.sha256(DATA).hexdigest())
        self.assertNotIn("docs", listed)                                      # directories are not files

    def test_errors_are_explained_in_plain_words(self):
        with self.assertRaisesRegex(hub.HubError, "gated"): hub.list_files("acme/gated-GGUF", base=self.hub.base)
        with self.assertRaisesRegex(hub.HubError, "does not have"): hub.list_files("acme/missing-GGUF", base=self.hub.base)
        with self.assertRaisesRegex(hub.HubError, "valid model name"): hub.list_files("../etc/passwd", base=self.hub.base)
        with self.assertRaisesRegex(hub.HubError, "Could not reach"): hub.search("x", base="http://127.0.0.1:9")

    def test_download_verifies_and_leaves_no_part_file(self):
        v = self.variant("Q4_K_M"); seen = []
        paths = hub.download(self.repo, v, self.root, lambda d, t: seen.append((d, t)), lambda: False, base=self.hub.base)
        target = self.root / "acme/Tiny-GGUF/Tiny-Q4_K_M.gguf"
        self.assertEqual(paths, [target.resolve()]); self.assertEqual(target.read_bytes(), DATA)
        self.assertFalse(list(self.root.rglob("*.part")))
        self.assertEqual(seen[-1], (len(DATA), len(DATA)))
        self.assertEqual(hub.local_state(self.repo, v, self.root), ("done", len(DATA)))

    def test_split_models_download_every_part_into_one_folder(self):
        v = self.variant("Q6_K"); seen = []
        paths = hub.download(self.repo, v, self.root, lambda d, t: seen.append((d, t)), lambda: False, base=self.hub.base)
        self.assertEqual([p.name for p in paths], ["Tiny-Q6_K-00001-of-00002.gguf", "Tiny-Q6_K-00002-of-00002.gguf"])
        self.assertEqual({p.parent for p in paths}, {(self.root / "acme/Tiny-GGUF/split").resolve()})
        self.assertEqual(seen[-1], (8000, 8000))

    def test_a_dropped_connection_resumes_with_a_range_request(self):
        v = self.variant("Q8_0")
        self.hub.cut_after["Tiny-Q8_0.gguf"] = 300_000                        # the first attempt dies part-way
        with self.assertRaises(hub.HubError): hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        part = self.root / "acme/Tiny-GGUF/Tiny-Q8_0.gguf.part"
        kept = part.stat().st_size; self.assertTrue(0 < kept < len(DATA) * 2)
        self.assertEqual(hub.local_state(self.repo, v, self.root)[0], "partial")
        self.hub.log.clear()
        hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertEqual((self.root / "acme/Tiny-GGUF/Tiny-Q8_0.gguf").read_bytes(), DATA * 2)           # whole and correct
        ranged = [h.get("Range") for path, h in self.hub.log if path.startswith("/cdn/")]
        self.assertEqual(ranged, [f"bytes={kept}-"])                                                      # it asked only for the rest

    def test_a_corrupted_download_is_discarded(self):
        v = self.variant("Q4_K_M")
        self.hub.repos[self.repo]["files"]["Tiny-Q4_K_M.gguf"] = b"\xff" * len(DATA)                    # the server now serves different bytes
        with self.assertRaisesRegex(hub.HubError, "checksum"):
            hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertFalse(list(self.root.rglob("*.gguf*")))

    def test_cancelling_keeps_the_partial_file_for_later(self):
        v = self.variant("Q8_0"); calls = []
        def stop(): calls.append(1); return len(calls) > 1
        with self.assertRaises(hub.DownloadCancelled): hub.download(self.repo, v, self.root, lambda d, t: None, stop, base=self.hub.base)
        self.assertTrue((self.root / "acme/Tiny-GGUF/Tiny-Q8_0.gguf.part").is_file())
        self.assertFalse((self.root / "acme/Tiny-GGUF/Tiny-Q8_0.gguf").exists())

    def test_it_refuses_when_the_disk_is_too_full(self):
        usage = namedtuple("usage", "total used free")
        with mock.patch("gui.huggingface.shutil.disk_usage", return_value=usage(10**12, 10**12 - 1000, 1000)):
            with self.assertRaisesRegex(hub.HubError, "disk space"):
                hub.download(self.repo, self.variant("Q4_K_M"), self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertFalse(list(self.root.rglob("*")))

    def test_an_already_downloaded_file_is_not_fetched_again(self):
        v = self.variant("Q4_K_M")
        hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.hub.log.clear()
        hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertFalse([p for p, _ in self.hub.log if p.startswith("/cdn/")])


class SafetyTests(unittest.TestCase):
    def test_server_supplied_paths_cannot_escape_the_download_folder(self):
        root = Path(tempfile.mkdtemp())
        for bad in ("../evil.gguf", "a/../../evil.gguf", "/etc/x.gguf"):
            with self.assertRaises(hub.HubError, msg=bad): hub.destination(root, "a/b", F(bad, 1))
        with self.assertRaisesRegex(hub.HubError, "Only .gguf"): hub.destination(root, "a/b", F("run.sh", 1))
        with self.assertRaises(hub.HubError): hub.destination(root, "../a", F("m.gguf", 1))
        self.assertEqual(hub.destination(root, "a/b", F("sub/m.gguf", 1)), (root / "a/b/sub/m.gguf").resolve())

    def test_a_symlink_inside_the_download_folder_cannot_lead_outside_it(self):
        root, outside = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        (root / "a").symlink_to(outside, target_is_directory=True)                   # root/a -> somewhere else
        with self.assertRaisesRegex(hub.HubError, "unsafe"): hub.destination(root, "a/b", F("m.gguf", 1))


if __name__ == "__main__":
    unittest.main()
