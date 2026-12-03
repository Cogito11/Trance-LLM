import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gui import storage
from gui.training import EventTail


class StorageTests(unittest.TestCase):
    def test_history_omits_interrupted_turns(self):
        messages=[{"role":"user","content":"First"},{"role":"assistant","content":"Answer","status":"complete"},
                  {"role":"user","content":"Second"},{"role":"assistant","content":"Partial","status":"cancelled"}]
        self.assertEqual(storage.completed_context(messages),[{"role":"user","content":"First"},{"role":"assistant","content":"Answer"}])

    def test_history_stays_strictly_alternating_when_single_messages_have_been_deleted(self):
        """Messages are deleted one at a time, so the history is not always question-and-answer pairs (the native engine rejects that)."""
        U=lambda text:{"role":"user","content":text}
        A=lambda text,status="complete":{"role":"assistant","content":text,"status":status}
        roles=lambda context:[m["role"] for m in context]
        texts=lambda context:[m["content"] for m in context]
        context=storage.completed_context([U("q1"),U("q2"),A("a2")])                      # the first reply was deleted
        self.assertEqual((roles(context),texts(context)),(["user","assistant"],["q1\n\nq2","a2"]))
        context=storage.completed_context([A("orphan"),U("q2"),A("a2")])                  # the first question was deleted
        self.assertEqual(texts(context),["q2","a2"],"a reply with no question before it is not sent")
        context=storage.completed_context([U("q1"),A("a1"),A("a1b"),U("q2"),A("a2")])     # a question between two replies was deleted
        self.assertEqual((roles(context),texts(context)),(["user","assistant","user","assistant"],["q1","a1\n\na1b","q2","a2"]))
        context=storage.completed_context([U("q1"),A("a1"),U("q2"),A("cut","cancelled"),U("q3"),A("a3")])
        self.assertEqual(texts(context),["q1","a1","q3","a3"],"a stopped reply still takes the question it answered with it")
        self.assertEqual(texts(storage.completed_context([U("q1"),A("a1"),U("q2")])),["q1","a1","q2"],"a question still waiting for its reply is kept")
        self.assertEqual(storage.completed_context([]),[])
        long=[m for n in range(300) for m in (U(f"q{n}"),A(f"a{n}"))]+[U("last")]
        context=storage.completed_context(long)
        self.assertLessEqual(len(context),400); self.assertEqual(context[0]["role"],"user"); self.assertEqual(context[-1]["content"],"last")

    def test_prompt_messages_end_on_one_user_turn(self):
        U=lambda text:{"role":"user","content":text}
        A=lambda text:{"role":"assistant","content":text,"status":"complete"}
        self.assertEqual(storage.prompt_messages([],"hi"),[U("hi")])
        self.assertEqual(storage.prompt_messages([U("q1"),A("a1")],"q2"),[U("q1"),{"role":"assistant","content":"a1"},U("q2")])
        self.assertEqual(storage.prompt_messages([U("q1"),A("a1"),U("q2")],"q3")[-1],U("q2\n\nq3"),"it is joined to a question that never got a reply")

    def test_atomic_unicode_history_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"history.json"
            storage.atomic_json(path,{"text":"你好 🌙\nquoted \"text\""})
            self.assertEqual(storage.read_json(path)["text"],"你好 🌙\nquoted \"text\"")
            self.assertEqual(len(list(Path(tmp).iterdir())),1)

    # Training settings and checkpoints are built here, so the tests need no config or model stored in the repository.
    def workspace(self):
        """A throwaway project folder holding a two-line data set and a tiny, valid optimizer checkpoint."""
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); root = Path(tmp.name)
        (root / "data").mkdir(); (root / "models").mkdir()
        (root / "data/train.txt").write_text("hello\nworld\n"); (root / "data/validation.txt").write_text("hello\n")
        vocab, ctx, width, layers, heads, ff = 259, 8, 16, 1, 2, 32
        params = 2*vocab*width + ctx*width + 2*width + vocab + layers*(4*width*width + 2*width*ff + 9*width + ff)
        model = root / "models/tiny.bin"
        model.write_bytes(struct.pack("<8sII6iQI4x", b"TAIGPT1\0", 2, 1, vocab, ctx, width, layers, heads, ff, 140, 1) + bytes(params*4*3))
        Path(str(model) + ".tok").write_bytes(b"tok")
        config = {"vocab_size": vocab, "context_length": ctx, "embedding_dim": width, "layers": layers, "attention_heads": heads,
                  "feed_forward_dim": ff, "batch_size": 2, "training_steps": 10, "eval_interval": 5, "checkpoint_interval": 5,
                  "learning_rate": 0.00025, "gradient_clip": 1.0, "seed": 4004,
                  "train_data": "data/train.txt", "validation_data": "data/validation.txt", "output_model": "models/new.bin"}
        return root, model, params, config

    def test_model_metadata_and_preserved_output(self):
        root, model, params, config = self.workspace()
        with patch.object(storage, "ROOT", root):
            info = storage.model_info(model)
            self.assertEqual((info["parameters"], info["step"], info["optimizer"]), (params, 140, True))
            self.assertEqual(storage.validate_config(config), config)
            with self.assertRaisesRegex(ValueError, "already exists"): storage.validate_config({**config, "output_model": "models/tiny.bin"})
            self.assertEqual(storage.validate_config({**config, "resume_model": "models/tiny.bin"})["resume_model"], "models/tiny.bin")
            with self.assertRaisesRegex(ValueError, "does not match"): storage.validate_config({**config, "resume_model": "models/tiny.bin", "layers": 2})
            final = root / "models/final.bin"   # a finished inference model has no optimizer state to resume from
            final.write_bytes(model.read_bytes()[:48] + struct.pack("<I", 0) + bytes(4) + bytes(params*4))
            Path(str(final) + ".tok").write_bytes(b"tok")
            with self.assertRaisesRegex(ValueError, "optimizer"): storage.validate_config({**config, "resume_model": "models/final.bin"})

    def test_invalid_training_settings_do_not_start_a_job(self):
        root, _, _, config = self.workspace()
        with patch.object(storage, "ROOT", root):
            for key, value in (("attention_heads", 9), ("learning_rate", float("nan")), ("training_steps", 0), ("dropout", .1)):
                with self.assertRaises(ValueError): storage.validate_config({**config, key: value})

    def test_log_tail_waits_for_complete_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"events.jsonl"; tail=EventTail(Path(tmp))
            path.write_bytes(b'{"event":"progress","step":25}')
            self.assertEqual(tail.read(),[])
            with path.open("ab") as f: f.write(b'\n{"event":"complete"}\n')
            self.assertEqual([e["event"] for e in tail.read()],["progress","complete"])
            self.assertEqual(tail.read(),[])


if __name__=="__main__": unittest.main()
