import json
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

    def test_real_model_metadata_and_preserved_output(self):
        info=storage.model_info(storage.ROOT/"models/trance1.1_21m.bin")
        self.assertEqual(info["parameters"],22475008)
        self.assertEqual(info["step"],140000)
        config=json.loads((storage.ROOT/"configs/trance1.2_30m.json").read_text())
        self.assertEqual(storage.validate_config(config),config)
        config["output_model"]="models/trance1.1_21m.bin"
        with self.assertRaisesRegex(ValueError,"already exists"): storage.validate_config(config)
        config["resume_model"]="models/trance1.1_21m.bin"
        with self.assertRaisesRegex(ValueError,"optimizer"): storage.validate_config(config)

    def test_invalid_training_settings_do_not_start_a_job(self):
        config=json.loads((storage.ROOT/"configs/trance1.2_30m.json").read_text())
        for key,value in (("attention_heads",9),("learning_rate",float("nan")),("training_steps",0),("dropout",.1)):
            invalid={**config,key:value}
            with self.assertRaises(ValueError): storage.validate_config(invalid)

    def test_log_tail_waits_for_complete_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"events.jsonl"; tail=EventTail(Path(tmp))
            path.write_bytes(b'{"event":"progress","step":25}')
            self.assertEqual(tail.read(),[])
            with path.open("ab") as f: f.write(b'\n{"event":"complete"}\n')
            self.assertEqual([e["event"] for e in tail.read()],["progress","complete"])
            self.assertEqual(tail.read(),[])


if __name__=="__main__": unittest.main()
