"""The Hugging Face client (gui/huggingface.py), tested against a local fake server: no internet needed."""
from __future__ import annotations

import hashlib
import io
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
        self.assertEqual([(v.label, sum(f.size for f in v.files), len(v.files)) for v in got], [("Q4_K_M", 400, 1), ("Q5_K_M", 600, 2), ("Q8_0", 800, 1)])   # smallest first
        self.assertEqual([[c.path for c in v.companions] for v in got], [["mmproj-x-F16.gguf"], [], ["mmproj-x-F16.gguf"]])                  # the lone projector beside the root files goes with them
        self.assertEqual([v.size for v in got], [1300, 600, 1700])                                                                          # and is part of what is downloaded
        self.assertEqual(got[1].key, "big/m-Q5_K_M-00001-of-00002.gguf")                                                                    # the first part is the one to load

    def test_the_projector_that_belongs_to_a_model_is_attached_not_offered(self):
        files = [F("LFM3-Audio-2B-Q4_K_M.gguf", 700), F("LFM3-Audio-2B-Q8_0.gguf", 1200), F("mmproj-LFM3-Audio-2B-Q4_0.gguf", 90),
                 F("mmproj-LFM3-Audio-2B-F16.gguf", 300), F("mmproj-LFM3-Audio-2B-Q8_0.gguf", 160), F("mmproj-Other-7B-F16.gguf", 999)]
        got = hub.variants(files)
        self.assertEqual([v.key for v in got], ["LFM3-Audio-2B-Q4_K_M.gguf", "LFM3-Audio-2B-Q8_0.gguf"])                                        # projectors are not choices
        self.assertEqual({c.path for v in got for c in v.companions}, {"mmproj-LFM3-Audio-2B-F16.gguf"})                                    # a speech model gets the full-precision codec
        self.assertEqual(got[0].size, 1000); self.assertEqual(len(got[0].files), 1)                                                         # a companion is not a "part"

    def test_a_vision_model_gets_the_quantization_the_model_cards_recommend(self):
        files = [F("Qwen3-VL-4B-Q4_K_M.gguf", 700), F("mmproj-Qwen3-VL-4B-F16.gguf", 300), F("mmproj-Qwen3-VL-4B-Q8_0.gguf", 160)]
        self.assertEqual([c.path for c in hub.variants(files)[0].companions], ["mmproj-Qwen3-VL-4B-Q8_0.gguf"])

    def test_projectors_are_matched_within_their_own_folder_and_never_guessed(self):
        files = [F("a/M-Q4_K_M.gguf", 10), F("a/mmproj-M-F16.gguf", 5), F("b/M-Q4_K_M.gguf", 10), F("b/mmproj-X-F16.gguf", 5), F("b/mmproj-Y-F16.gguf", 5)]
        got = {v.key: [c.path for c in v.companions] for v in hub.variants(files)}
        self.assertEqual(got, {"a/M-Q4_K_M.gguf": ["a/mmproj-M-F16.gguf"], "b/M-Q4_K_M.gguf": []})          # two projectors, neither named for the model: none

    def test_mtp_drafters_are_not_offered_as_models(self):
        files = [F("m-Q4_K_M.gguf", 400), F("mtp-m.gguf", 20), F("MTP/mtp-m-Q4_0.gguf", 14), F("MTP/m-Q8_0-MTP.gguf", 30)]
        self.assertEqual([v.key for v in hub.variants(files)], ["m-Q4_K_M.gguf"])

    def test_importance_matrices_are_not_offered_as_models(self):
        files = [F("m-Q4_K_M.gguf", 400), F("imatrix_unsloth.gguf", 9), F("imatrix.gguf", 9), F("m-imatrix.gguf", 9)]
        self.assertEqual([v.key for v in hub.variants(files)], ["m-Q4_K_M.gguf"])

    def test_a_full_model_with_mtp_in_its_name_is_still_offered(self):
        files = [F("m-MTP-Q4_K_M.gguf", 400), F("m-Q8_0-MTP.gguf", 800)]
        self.assertEqual(len(hub.variants(files)), 2)

    def test_a_file_without_a_recognisable_quantization_is_labelled_by_name(self):
        self.assertEqual(hub.variants([F("tiny-model.gguf", 5)])[0].label, "tiny-model")


class QueryTests(unittest.TestCase):
    def test_links_and_full_names_point_straight_at_a_model(self):
        for text in ("Qwen/Qwen3-8B-GGUF", "https://huggingface.co/Qwen/Qwen3-8B-GGUF", "huggingface.co/Qwen/Qwen3-8B-GGUF/tree/main",
                     "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf?download=true", "hf.co/Qwen/Qwen3-8B-GGUF"):
            self.assertEqual(hub.parse_query(text).repo_id, "Qwen/Qwen3-8B-GGUF", text)
        for text in ("qwen", "qwen 7b", "https://example.com/a/b"):
            self.assertEqual(hub.parse_query(text).repo_id, "", text)

    def test_several_words_become_one_search_term_and_checks(self):
        got = hub.parse_query("7b qwen2.5 instruct gguf q5_k_m")
        self.assertEqual((got.term, got.words, got.quant), ("qwen2.5", ("7b", "instruct"), "Q5_K_M"))
        self.assertEqual(hub.parse_query("qwen 7b instruct").term, "qwen")           # not the longest word
        self.assertEqual(hub.parse_query("uncensored gemma").term, "gemma")
        self.assertEqual(hub.parse_query("llama 3.1").term, "llama")
        self.assertEqual(hub.parse_query("Q4"), hub.Query(quant="Q4"))
        self.assertEqual(hub.parse_query("   "), hub.Query())

    def test_words_match_however_the_name_is_punctuated(self):
        self.assertTrue(hub.matches("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", ("llama3.1", "8b", "instruct")))
        self.assertTrue(hub.matches("a/Qwen2.5-7B-GGUF", ("7b",)))
        for name in ("a/Qwen-17B-GGUF", "a/SmolLM2-1.7B-GGUF"):
            self.assertFalse(hub.matches(name, ("7b",)), name)               # a size is a whole number, not a substring

    def test_parameter_counts_and_short_names_come_from_the_repository_name(self):
        for name, want in [("a/Qwen3-8B-GGUF", 8_000_000_000), ("a/SmolLM2-1.7B", 1_700_000_000), ("a/Mixtral-8x7B-v0.1", 56_000_000_000),
                           ("a/Qwen3-30B-A3B-GGUF", 30_000_000_000), ("a/tiny-135M", 135_000_000), ("a/Phi-4-mini", 0), ("a/model-4bit", 0)]:
            self.assertEqual(hub.params_from_name(name), want, name)
        self.assertEqual((hub.Repo("acme/Tiny-8B-GGUF").name, hub.Repo("acme/Tiny-8B-GGUF").author), ("Tiny-8B", "acme"))


class SearchPageTests(unittest.TestCase):
    def setUp(self):
        def repo(downloads, params=0, **extra):
            return {"downloads": downloads, "params": params, "files": {}, **extra}
        self.hub = FakeHub({
            "acme/Llama-3B-Instruct-GGUF": repo(50, 3_000_000_000, arch="llama", context=8192, license="mit"),
            "acme/Llama-8B-Instruct-GGUF": repo(40, 8_000_000_000),
            "other/Llama-8B-Base-GGUF": repo(30, 8_000_000_000),
            "other/Llama-70B-Instruct-GGUF": repo(20, 70_000_000_000, gated="manual"),
        }).start()
        self.addCleanup(self.hub.stop)

    def names(self, page):
        return [r.id for r in page.repos]

    def test_results_carry_what_the_page_shows(self):
        first = hub.search_page("llama", base=self.hub.base).repos[0]
        self.assertEqual((first.params, first.architecture, first.context, first.license, first.pipeline, first.gated),
                         (3_000_000_000, "llama", 8192, "mit", "text-generation", False))
        self.assertIn("gguf", self.hub.queries[-1]["expand[]"])

    def test_every_word_has_to_match(self):
        self.assertEqual(self.names(hub.search_page("llama 8b instruct", base=self.hub.base)), ["acme/Llama-8B-Instruct-GGUF"])
        self.assertEqual(self.hub.queries[0]["search"], ["llama"])             # the family is sent; the rest are checked here

    def test_a_few_hits_also_try_the_next_telling_word(self):
        for i in range(320):                                    # push the wanted one past everything the first word reaches
            self.hub.repos[f"crowd/Llama-{i}-GGUF"] = {"downloads": 1000 + i, "files": {}}
        got = hub.search_page("llama base", base=self.hub.base)
        self.assertEqual(self.names(got), ["other/Llama-8B-Base-GGUF"])
        self.assertEqual([q["search"] for q in self.hub.queries][-1], ["base"])

    def test_sizes_are_sent_as_short_numbers(self):
        hub.search_page(base=self.hub.base, max_params=40_563_617_284)
        self.assertEqual(self.hub.queries[-1]["num_parameters"], ["max:40.6B"])

    def test_filters_are_sent_and_applied(self):
        got = hub.search_page(base=self.hub.base, author="other", hide_gated=True)
        self.assertEqual(self.names(got), ["other/Llama-8B-Base-GGUF"])
        self.assertEqual((self.hub.queries[-1]["author"], self.hub.queries[-1]["gated"]), (["other"], ["false"]))
        got = hub.search_page(base=self.hub.base, min_params=5_000_000_000, max_params=10_000_000_000)
        self.assertEqual(self.names(got), ["acme/Llama-8B-Instruct-GGUF", "other/Llama-8B-Base-GGUF"])
        self.assertEqual(self.hub.queries[-1]["num_parameters"], ["min:5B,max:10B"])

    def test_speech_filter_combines_with_publisher_pagination_and_login_filters(self):
        for name in ("First", "Second", "Third"):
            self.hub.repos[f"acme/{name}"] = {"pipeline": hub.STT, "gated": name == "Third", "files": {}}
        options = dict(base=self.hub.base, task=hub.STT, author="acme", hide_gated=True, limit=1)
        first = hub.search_page(**options)
        second = hub.search_page(after=first.next_url, **options)
        self.assertEqual(set(self.names(first) + self.names(second)), {"acme/First", "acme/Second"})
        self.assertFalse(second.next_url)
        self.assertEqual(self.hub.queries[-1]["pipeline_tag"], [hub.STT])

    def test_following_pages(self):
        first = hub.search_page(base=self.hub.base, limit=3)
        self.assertEqual(len(first.repos), 3); self.assertTrue(first.next_url)
        second = hub.search_page(base=self.hub.base, limit=3, after=first.next_url)
        self.assertEqual(self.names(second), ["other/Llama-70B-Instruct-GGUF"]); self.assertEqual(second.next_url, "")

    def test_a_next_page_on_another_server_is_not_followed(self):
        with mock.patch.object(hub, "_json", return_value=([], '<https://elsewhere.example/api/models?cursor=1>; rel="next"')):
            self.assertEqual(hub.search_page(base=self.hub.base).next_url, "")

    def test_a_server_that_refuses_the_extra_fields_still_returns_results(self):
        self.hub.reject_expand = True
        self.assertEqual(len(hub.search_page("llama", base=self.hub.base).repos), 4)
        self.assertNotIn("expand[]", self.hub.queries[-1])
        self.assertEqual(hub.get_repo("acme/Llama-3B-Instruct-GGUF", base=self.hub.base).name, "Llama-3B-Instruct")

    def test_one_model_by_name(self):
        self.assertEqual(hub.get_repo("acme/Llama-8B-Instruct-GGUF", base=self.hub.base).params, 8_000_000_000)
        with self.assertRaises(hub.HubError) as caught: hub.get_repo("acme/nope", base=self.hub.base)
        self.assertEqual(caught.exception.code, 401)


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

    def test_a_projector_is_downloaded_checked_and_resumed_with_its_model(self):
        self.hub.stop()
        files = {"Voice-Q4_K_M.gguf": DATA, "mmproj-Voice-F16.gguf": b"P" * 4000}
        self.hub = FakeHub({"acme/Voice-GGUF": {"downloads": 1, "files": files}}).start()
        v = next(iter(hub.variants(hub.list_files("acme/Voice-GGUF", base=self.hub.base))))
        self.assertEqual((len(v.files), len(v.companions), v.size), (1, 1, len(DATA) + 4000))
        self.assertEqual(hub.local_state("acme/Voice-GGUF", v, self.root), ("none", 0))
        paths = hub.download("acme/Voice-GGUF", v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertEqual([p.name for p in paths], ["Voice-Q4_K_M.gguf", "mmproj-Voice-F16.gguf"])
        self.assertEqual({p.parent for p in paths}, {(self.root / "acme/Voice-GGUF").resolve()})              # beside the model, where the app looks for it
        self.assertEqual(hub.local_state("acme/Voice-GGUF", v, self.root)[0], "done")
        (self.root / "acme/Voice-GGUF/mmproj-Voice-F16.gguf").unlink()                                          # an older download made without it
        self.assertEqual(hub.local_state("acme/Voice-GGUF", v, self.root)[0], "partial")                      # offers to fetch what is missing
        hub.download("acme/Voice-GGUF", v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertEqual(hub.local_state("acme/Voice-GGUF", v, self.root)[0], "done")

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

    def test_a_resume_answered_from_the_wrong_place_starts_over_instead_of_gluing_bytes(self):
        v = self.variant("Q8_0")
        self.hub.cut_after["Tiny-Q8_0.gguf"] = 300_000
        with self.assertRaises(hub.HubError): hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.hub.range_from_wrong_place = True; self.hub.log.clear()
        hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertEqual((self.root / "acme/Tiny-GGUF/Tiny-Q8_0.gguf").read_bytes(), DATA * 2)          # still whole and correct
        asked = [h.get("Range") for path, h in self.hub.log if path.startswith("/cdn/")]
        self.assertEqual(len(asked), 2); self.assertIsNotNone(asked[0]); self.assertIsNone(asked[1])     # it noticed, then asked for everything

    def test_an_absurdly_large_reply_is_refused(self):
        self.hub.huge_reply = hub.MAX_REPLY + 10
        with self.assertRaisesRegex(hub.HubError, "larger than any real one"): hub.search_page("tiny", base=self.hub.base)

    def test_a_corrupted_download_is_discarded(self):
        v = self.variant("Q4_K_M")
        self.hub.repos[self.repo]["files"]["Tiny-Q4_K_M.gguf"] = b"\xff" * len(DATA)                    # the server now serves different bytes
        with self.assertRaisesRegex(hub.HubError, "checksum"):
            hub.download(self.repo, v, self.root, lambda d, t: None, lambda: False, base=self.hub.base)
        self.assertFalse(list(self.root.rglob("*.gguf*")))

    def test_cancelling_keeps_the_partial_file_for_later(self):
        v = self.variant("Q8_0"); progress = []
        with self.assertRaises(hub.DownloadCancelled):
            hub.download(self.repo, v, self.root, lambda d, t: progress.append(d), lambda: bool(progress), base=self.hub.base)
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


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.target = Path(tmp.name) / "model.gguf"
        self.part = self.target.with_suffix(".gguf.part")
        self.file = F(self.target.name, 6, hashlib.sha256(b"abcdef").hexdigest())

    def reply(self, data, status=200, header=""):
        response = io.BytesIO(data)
        response.status = status
        response.headers = {"Content-Range": header} if header else {}
        return response

    def fetch(self, *replies):
        with mock.patch.object(hub, "_request", side_effect=replies):
            hub._fetch("a/b", self.file, self.target, lambda n: None, lambda: False, hub.HUB)

    def test_resume_only_appends_an_exact_range(self):
        self.part.write_bytes(b"abc")
        self.fetch(self.reply(b"def", 206, "bytes 3-5/6"))
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        for bad in ("", "garbage", "bytes 2-5/6", "bytes 3-9/10"):
            self.part.write_bytes(b"abc")
            self.fetch(self.reply(b"bad", 206, bad), self.reply(b"abcdef"))
            self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_invalid_range_keeps_existing_bytes_if_retry_fails(self):
        self.part.write_bytes(b"abc")
        with self.assertRaises(hub.HubError):
            self.fetch(hub.HubError("range", 416), hub.HubError("offline"))
        self.assertEqual(self.part.read_bytes(), b"abc")

    def test_download_cannot_exceed_advertised_size(self):
        with self.assertRaisesRegex(hub.HubError, "published file size"):
            self.fetch(self.reply(b"abcdefg"))
        self.assertEqual(self.part.stat().st_size, 0)
        self.assertFalse(self.target.exists())

    def test_linked_partial_is_left_alone(self):
        original = self.target.parent / "other"
        original.write_bytes(b"abc")
        try: self.part.symlink_to(original)
        except OSError: self.skipTest("links unavailable")
        with self.assertRaises(hub.HubError): self.fetch()
        self.assertEqual(original.read_bytes(), b"abc")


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
