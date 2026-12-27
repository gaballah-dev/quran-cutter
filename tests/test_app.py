"""The queue, results folder and summary, with recognition replaced by a stub."""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import app


def tone(path, seconds=6):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(32000)
        w.writeframes((np.sin(np.arange(32000 * seconds) / 12) * 8000).astype(np.int16).tobytes())


def found():
    return {"duration": 6.0, "wave": [], "words": [], "sections": [
        {"id": 0, "start": 0.2, "end": 1.0, "from": (1, 2), "to": (1, 7), "fatiha": True, "clear": 1},
        {"id": 1, "start": 1.0, "end": 4.0, "from": (47, 1), "to": (47, 2), "fatiha": False, "clear": 1}]}


class Folder(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name)
        for k, v in {"WORK": self.dir / "w", "OUT": self.dir / "o", "QUEUE": self.dir / "w" / "queue.json"}.items():
            p = mock.patch.object(app, k, v)
            p.start()
            self.addCleanup(p.stop)
        (self.dir / "w").mkdir()
        app.jobs.clear()
        app.state.update(paused=False, speed=0.0)
        self.src = self.dir / "تراويح"
        tone(self.src / "أ .wav")
        tone(self.src / "ليلة" / "ب.wav")
        (self.src / "ملاحظات.txt").write_text("x", "utf-8")

    def run_all(self, analyse):
        class Done(Exception):
            pass
        with mock.patch.object(app.pipeline, "analyse", analyse), mock.patch.object(app, "keep_awake"), \
                mock.patch.object(app.wake, "wait", side_effect=Done), mock.patch("traceback.print_exc"):
            with self.assertRaises(Done):
                app.worker()

    def test_folder_results_are_mirrored_and_originals_untouched(self):
        before = {f: f.read_bytes() for f in self.src.rglob("*") if f.is_file()}
        self.assertEqual(len(app.accept([self.src])), 2)
        self.run_all(lambda p, cb: found())
        res = self.src / app.RESULTS
        self.assertEqual({str(f.relative_to(res)) for f in res.rglob("*") if f.is_file()},
                         {"أ.mp3", "ليلة\\ب.mp3", app.SUMMARY})
        self.assertAlmostEqual(app.engine.probe(res / "أ.mp3")["duration"], 3.0, delta=0.15)      # without Al-Fatiha
        self.assertIn("خلص 2 من 2", (res / app.SUMMARY).read_text("utf-8"))
        for f, b in before.items():
            self.assertEqual(f.read_bytes(), b)
        app.jobs.clear()
        self.assertEqual(len(app.accept([self.src])), 2)       # results are never taken as input

    def test_one_bad_file_does_not_stop_the_rest(self):
        def analyse(p, cb):
            if p.endswith("ب.wav"):
                raise ValueError("تالف")
            return found()
        app.accept([self.src])
        self.run_all(analyse)
        self.assertEqual(sorted(j["state"] for j in app.jobs.values()), ["error", "ready"])
        self.assertIn("تالف", (self.src / app.RESULTS / app.SUMMARY).read_text("utf-8"))

    def test_nothing_recited_writes_no_audio(self):
        app.accept([self.src])
        self.run_all(lambda p, cb: {**found(), "sections": []})
        self.assertEqual(list((self.src / app.RESULTS).rglob("*.mp3")), [])

    def test_resume_after_a_sudden_stop(self):
        ids = app.accept([self.src])
        app.jobs[ids[0]]["state"] = "working"
        app.save_queue()
        app.jobs.clear()
        app.restore()
        self.assertEqual([j["state"] for j in app.jobs.values()], ["waiting", "waiting"])
        app.jobs[ids[0]]["state"] = "ready"                     # said ready, but its result is missing
        app.save_queue()
        app.jobs.clear()
        app.restore()
        self.assertEqual(app.jobs[ids[0]]["state"], "waiting")

    def test_single_files_go_first_and_pause_holds(self):
        app.accept([self.src])
        tone(self.dir / "ج.wav")
        one = app.accept([self.dir / "ج.wav"])[0]
        self.assertEqual(app.next_job()["id"], one)
        app.state["paused"] = True
        self.assertIsNone(app.next_job())


if __name__ == "__main__":
    unittest.main()
