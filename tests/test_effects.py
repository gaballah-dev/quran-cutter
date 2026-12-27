"""Sound improvements, measured on made-up sound."""
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import app
import effects as E
import engine
import pipeline as P

RATE = 32000


def through(x, rate=RATE, seconds=None, **fx):
    c = E.Chain(E.settings(fx), rate, x.shape[0], seconds)
    return np.concatenate([b for i in range(0, x.shape[1], 5000) for b in c.push(x[:, i:i + 5000])] + c.flush(), 1)


def tone(f, seconds=4, amp=0.1):
    return (amp * np.sin(2 * np.pi * f * np.arange(int(RATE * seconds)) / RATE)).astype(np.float32)[None]


def db(x):
    return 10 * np.log10((x ** 2).mean() + 1e-12)


class Sound(unittest.TestCase):
    def test_nothing_chosen_changes_nothing(self):
        x = tone(500)
        self.assertTrue(E.idle(E.settings({})))
        y = through(x)
        self.assertEqual(y.shape, x.shape)
        self.assertLess(abs(db(y) - db(x)), 0.1)

    def test_senseless_settings_are_refused(self):
        s = E.settings({"noise": 900, "volume": "x", "speed": None, "echo": float("nan"), "other": 3})
        self.assertEqual((s["noise"], s["volume"], s["speed"], s["echo"], "other" in s), (100, 0, 100, 0, False))

    def test_level_and_no_distortion(self):
        self.assertAlmostEqual(db(through(tone(500), volume=6)) - db(tone(500)), 6, delta=0.3)
        self.assertAlmostEqual(db(through(tone(500), volume=-10)) - db(tone(500)), -10, delta=0.3)
        self.assertLessEqual(np.abs(through(tone(500, amp=0.6), volume=20)).max(), 0.96)

    def test_noise_goes_and_voice_stays(self):
        n = np.random.default_rng(1).standard_normal(RATE * 8).astype(np.float32)[None] * 0.01
        voice = tone(600, 8) * (np.arange(RATE * 8) // RATE % 2)
        y = through(voice + n, noise=60)
        quiet, loud = slice(int(6.3 * RATE), int(6.8 * RATE)), slice(int(5.3 * RATE), int(5.8 * RATE))
        self.assertLess(db(y[:, quiet]), db(n) - 8)
        self.assertLess(abs(db(y[:, loud]) - db(voice[:, loud])), 1)

    def test_hum_goes(self):
        self.assertLess(db(through(tone(50), hum=1)[:, RATE:]), db(tone(50)) - 20)
        self.assertLess(abs(db(through(tone(500), hum=1)) - db(tone(500))), 0.5)

    def test_quiet_part_is_raised(self):
        x = np.concatenate([tone(500, 8, 0.4), tone(500, 8, 0.05)], 1)
        y = through(x, even=80)
        gap = lambda a: db(a[:, 2 * RATE:6 * RATE]) - db(a[:, 11 * RATE:15 * RATE])
        self.assertLess(gap(y), gap(x) - 6)

    def test_speed_and_pitch(self):
        top = lambda y: np.abs(np.fft.rfft(y[0, RATE:3 * RATE])).argmax() / 2
        y = through(tone(500, 8), speed=80)
        self.assertAlmostEqual(y.shape[1] / RATE, 10, delta=0.15)
        self.assertAlmostEqual(top(y), 500, delta=5)
        y = through(tone(500, 8), pitch=-2)
        self.assertAlmostEqual(y.shape[1] / RATE, 8, delta=0.15)
        self.assertAlmostEqual(top(y), 500 * 2 ** (-2 / 12), delta=5)

    def test_echo_dies_after_the_sound(self):
        for x in (tone(500, 2), np.repeat(tone(500, 2), 2, 0)):
            y = through(x, echo=50, room=50)
            tail = y[:, 2 * RATE:]
            self.assertGreater(db(tail[:, :RATE // 4]), db(x) - 25)
            self.assertLess(db(tail[:, -RATE // 4:]), db(x) - 45)

    def test_fades(self):
        y = through(tone(500, 8), seconds=8, fade_in=2, fade_out=2)
        self.assertLess(db(y[:, :RATE // 4]), db(tone(500)) - 15)
        self.assertLess(db(y[:, -RATE // 4:]), db(tone(500)) - 15)
        self.assertLess(abs(db(y[:, 3 * RATE:5 * RATE]) - db(tone(500))), 0.3)


class Files(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name)
        self.src = self.dir / "a.wav"
        with wave.open(str(self.src), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(44100)
            t = np.arange(44100 * 30) / 44100
            x = np.where(t < 10, np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 900 * t)) * 6000
            w.writeframes(np.repeat(x[:, None], 2, 1).astype("<i2").tobytes())

    def test_sample_is_taken_at_the_pointer(self):
        for at, hz in ((0, 300), (12, 900)):
            b = E.sample(self.src, at, 5, E.settings({"noise": 20, "speed": 80}))
            f = self.dir / "s.wav"
            f.write_bytes(b)
            x = engine.decode(f)
            self.assertAlmostEqual(len(x) / 16000, 6.25, delta=0.2)
            self.assertAlmostEqual(np.abs(np.fft.rfft(x[16000:48000])).argmax() / 2, hz, delta=5)

    def test_improved_copy_is_a_separate_file(self):
        cut = self.dir / "سورة.mp3"
        cut.write_text("cut")
        j = {"id": "a", "path": str(self.src), "target": str(cut), "name": "a.wav", "root": ""}
        data = {"sections": [{"start": 2, "end": 6, "keep": True}, {"start": 6, "end": 12, "keep": False},
                             {"start": 12, "end": 20, "keep": True}]}
        with mock.patch.object(app, "jobs", {"a": j}):
            with self.assertRaises(ValueError):
                app.improve(j, data, {"room": 70})
            t = app.improve(j, data, {"volume": 6, "even": 10, "noise": 20})
        self.assertEqual((t.name, cut.read_text(), j["target"]), ("سورة (محسّن).mp3", "cut", str(cut)))
        self.assertAlmostEqual(engine.probe(t)["duration"], 12, delta=0.15)
        self.assertEqual(engine.probe(t)["channels"], 2)


if __name__ == "__main__":
    unittest.main()
