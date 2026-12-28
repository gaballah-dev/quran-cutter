"""Quick tests that need no recording. Run: .venv\\Scripts\\python -m unittest discover tests"""
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import app
import engine
import pipeline as P
from app import clean
from matcher import Mushaf, align

M = Mushaf()


def ayah(s, a, skip=0):
    return [w for w, r in zip(M.words, M.ref) if r[:2] == (s, a)][skip:]


def stream(*parts):
    ws, t, prayer = [], 0.0, []
    for p in parts:
        if isinstance(p, (int, float)):
            t += p
            continue
        for w in p.split() if isinstance(p, str) else p:
            ws.append({"w": w, "s": t, "e": t + 0.6, "p": 1.0})
            t += 0.6
    return ws


def runs(ws):
    q = P.settle(ws, align(M, [w["w"] for w in ws]), M)
    return q, P.find_runs(ws, q, M)


class Matching(unittest.TestCase):
    def test_text_is_whole(self):
        self.assertEqual(len(M.ayah_len), 6236)
        self.assertEqual(len({r[0] for r in M.ref}), 114)

    def test_prayer_words_are_dropped(self):
        fatiha = [w for a in range(2, 8) for w in ayah(1, a)]
        ws = stream("الله اكبر", 2, fatiha, 0.5, "امين", 2, ayah(47, 1, 4), ayah(47, 2), "الله اكبر", 5,
                    "سبحان ربي العظيم", 3, "سمع الله لمن حمده ربنا ولك الحمد الله اكبر", 5, "سبحان ربي الاعلى",
                    3, "السلام عليكم ورحمة الله")
        q, r = runs(ws)
        self.assertEqual(len(r), 2)
        self.assertEqual([M.ref[q[r[0][0]]][:2], M.ref[q[r[0][-1]]][:2]], [(1, 2), (1, 7)])
        self.assertEqual([M.ref[q[r[1][0]]][:2], M.ref[q[r[1][-1]]][:2]], [(47, 1), (47, 2)])

    def test_muddled_reading_is_kept(self):
        fuzz = "بطلخ دغشر قسنط زلفحم خنذر".split()
        fatiha = [w for a in range(2, 8) for w in ayah(1, a)]
        ws = stream(fatiha, 4, ayah(85, 1, 4), ayah(85, 2), ayah(85, 3), ayah(85, 4), 4, fuzz, 1,
                    "الله اكبر", 8, "سمع الله لمن حمده")
        q, r = runs(ws)
        self.assertEqual(len(r), 2)
        a, b = P.widen(r[1], ws, q, M, r[0][-1], len(ws), True)
        self.assertEqual(ws[b]["w"], "خنذر")

    def test_prayer_is_known_without_its_fatiha(self):
        read = ayah(3, 50) + ayah(3, 51)
        self.assertGreaterEqual(P.lone_calls(stream(read, 1, "قل", 15, "سبع الله المنفق", 16, "الله", 15, "الله", 27, "كان")), 2)
        self.assertEqual(P.lone_calls(stream(read, 3, ayah(3, 52), 6, ayah(3, 53))), 0)

    def test_short_surah_after_fatiha_is_kept(self):
        fatiha = [w for a in range(2, 8) for w in ayah(1, a)]
        heard = "وإن عصوا إن الإنسان يدعون إلى الذين آمنوا وعملوا الصالحات وتواصوا من أهل وتواصوا من صبر"      # Al-Asr, as it was written
        ws = stream(fatiha, 4, heard, 12, "سمع الله لمن حمده", 5, fatiha, 1, "الله", 9, "سمع الله لمن حمده")
        q, r = runs(ws)
        r = P.add_short(r, ws, q, M)
        self.assertEqual([int(M.surah[q[k[0]]]) for k in r], [1, 103, 1])     # and nothing after the last one
        self.assertEqual((ws[r[1][0]]["w"], ws[r[1][-1]]["w"]), ("وإن", "صبر"))

    def test_badly_heard_ayat_beside_a_reading_are_kept(self):
        heard = "قالوا نعمل الحسن أنها عاكفين قال لا يستون قل المدعون أو ينفعونهم يومئوبون قالوا يومئذ آباء لا كاني"     # 26:71-74, as written
        read = ayah(26, 74, 5) + [w for k in range(75, 80) for w in ayah(26, k)]
        for ws in (stream(heard, 1, read), stream("الله اكبر", 3, heard, 1, read)):
            q, r = runs(ws)
            first = len(ws) - len(read) - len(heard.split())
            self.assertGreater(r[0][0], first + 9)
            r = P.add_kin(r, ws, q, M)
            self.assertEqual(len(r), 1)
            self.assertLessEqual(r[0][0], first + 1)
            self.assertIn(M.ref[q[r[0][0]]][:2], [(26, 70), (26, 71)])

    def test_unheard_middle_is_kept_only_where_the_time_fits(self):
        read = lambda a, b: [w for k in range(a, b) for w in ayah(19, k)]
        fuzz = "بطلخ دغشر قسنط زلفحم خنذر".split()

        def spoken(ws):                                       # each word takes time by its letters
            t = 0.0
            for w in ws:
                w["s"], w["e"] = t, t + 0.12 * len(P.fold(w["w"]))
                t = w["e"]
            return ws

        a, mid, b = read(2, 16), read(16, 24), read(24, 40)
        whole = spoken(stream(a, mid, b))
        talk = [dict(w) for w in whole]                       # other words in the very same time are not reading
        for k in range(len(a), len(a) + len(mid)):
            talk[k]["w"] = fuzz[k % 5]
            whole[k]["w"] = "".join("ث" if (3 * i + k) % 10 < 3 else c for i, c in enumerate(P.fold(whole[k]["w"])))
        q, r = runs(talk)
        P.add_kin(r, talk, q, M)
        self.assertLess(sum(bool(w.get("kin")) for w in talk), 6)
        q, r = runs(whole)
        self.assertEqual(len(P.add_kin(r, whole, q, M)), 1)
        self.assertTrue(all(k in P.add_kin(r, whole, q, M)[0] for k in range(len(a), len(a) + len(mid))))
        late = [dict(w) for w in whole]                       # talk that takes a minute and a half longer than the ayat
        for k, w in enumerate(late):
            w.pop("kin", None)
            add = lambda n: 90 * min(max(n - len(a), 0), len(mid)) / len(mid)
            w["s"], w["e"] = w["s"] + add(k), w["e"] + add(k + 1)
        q, r = runs(late)
        P.add_kin(r, late, q, M)
        self.assertLess(sum(bool(w.get("kin")) for w in late), 6)

    def test_lost_reading_is_found_in_the_whole_mushaf_and_talk_is_not(self):
        def blur(w, k):                                       # every fourth letter wrong, so that no word matches well
            f = P.fold(w)
            return "".join("ث" if (i + k) % 4 == 0 else c for i, c in enumerate(f))

        heard = [blur(w, k) for k, w in enumerate(w for a in range(41, 46) for w in ayah(29, a))]
        ws = stream(heard)
        q, r = [-1] * len(ws), []
        r = P.add_kin(P.add_lost(r, ws, q, M), ws, q, M)
        self.assertEqual({int(M.surah[q[i]]) for k in r for i in k}, {29})
        self.assertGreater(sum(map(len, r)), 0.8 * len(ws))
        talk = ("النهارده هنتكلم مع بعض عن الصبر وازاي الواحد يصبر على المشاكل اللي بتقابله في البيت والشغل وبعدين "
                "نشوف مع بعض قصة حصلت زمان لواحد كان مسافر ومعاه فلوس كتير وضاعت منه في الطريق ورجع لأهله من غير حاجة")
        ws = stream(talk)
        self.assertEqual(P.add_lost([], ws, [-1] * len(ws), M), [])

    def test_lone_end_of_a_fatiha_is_not_the_reading(self):
        heard = "قه المص فيه صراط الذين انعم عليهم وان يغضوب عليهم ولا الضالين"      # its beginning was lost
        ws = stream(heard, 2, ayah(16, 30), ayah(16, 31), ayah(16, 32), ayah(16, 33))
        q, r = runs(ws)
        self.assertEqual([int(M.surah[q[x[0]]]) for x in r], [1, 16])
        self.assertIn(r[1][0] - len(heard.split()), (0, 1))
        ws = stream(ayah(1, 1), ayah(26, 84), ayah(26, 85), ayah(26, 86), ayah(26, 87))          # ends with "mina d-dallin"
        self.assertEqual(P.lone_ends(ws, [100] * len(ws), M), [])

    def test_talk_beside_a_reading_is_not_kin(self):
        talk = "ومن يضلل فلا هادي له وأشهد ولا إل وأشد أن محمدا عبده ورسوله نظم لحبثه ورسله يا أيام دينا نقط"
        read = ayah(3, 102) + ayah(3, 103)
        ws = stream(talk, 1, read, 1, talk)
        q, r = runs(ws)
        P.add_kin(r, ws, q, M)
        self.assertLessEqual(sum(bool(w.get("kin")) for w in ws), 2)

    def test_loud_reading_without_words_is_not_a_rest(self):
        ws = [{"w": "ا", "s": 0, "e": 1}, {"w": "ب", "s": 9, "e": 10}, {"w": "ت", "s": 18, "e": 19}]
        db = np.full(400, -20.0)
        db[200:360] = -60                                    # quiet from 10 to 18, loud from 1 to 9
        P.mark_rests(ws, db)
        self.assertLess(P.rest(ws, 1), 0.2)
        self.assertAlmostEqual(P.rest(ws, 2), 8, delta=0.2)

    def test_tasleem_is_not_kept_as_an_ayah(self):
        fatiha = [w for k in range(2, 8) for w in ayah(1, k)]
        ws = stream(fatiha, 4, ayah(28, 29), ayah(28, 30), ayah(28, 31), 1, "الله اكبر", 40, ayah(24, 10), 5)
        x = np.zeros(int((ws[-1]["e"] + 5) * 16000), np.float32)
        for w in ws:
            x[int(w["s"] * 16000):int(w["e"] * 16000)] = np.random.default_rng(0).normal(0, .1, int(w["e"] * 16000) - int(w["s"] * 16000))
        with mock.patch.object(engine, "decode", lambda p: x), mock.patch.object(P, "tools", lambda: (M, None)):
            got = P.analyse("x", words=ws)["sections"]
        self.assertEqual([(s["from"][0], s["fatiha"]) for s in got], [(1, True), (28, False)])
        ws = stream("الله اكبر", 20, ayah(24, 10), 9, "الله اكبر", 20, ayah(28, 29), ayah(28, 30), ayah(28, 31), ayah(28, 32), 1, "الله اكبر", 5)
        x = np.zeros(int((ws[-1]["e"] + 5) * 16000), np.float32)
        for w in ws:
            x[int(w["s"] * 16000):int(w["e"] * 16000)] = np.random.default_rng(0).normal(0, .1, int(w["e"] * 16000) - int(w["s"] * 16000))
        with mock.patch.object(engine, "decode", lambda p: x), mock.patch.object(P, "tools", lambda: (M, None)):
            got = P.analyse("x", words=ws)["sections"]      # the first piece is dropped, and nothing stands before the next
        self.assertEqual([s["from"][0] for s in got], [28])

    def test_allahu_akbar_is_ritual_except_in_the_ayah(self):
        ws = stream(ayah(22, 18), 1, "الله اكمر")
        self.assertEqual([P.is_ritual(ws, len(ws) - k) for k in (3, 2, 1)], [False, True, True])
        ws = stream(ayah(29, 45))
        self.assertFalse(any(P.is_ritual(ws, i) for i in range(len(ws))))

    def test_fatiha_with_unheard_ending_leaves_the_surah_whole(self):
        heard = [w for k in range(2, 7) for w in ayah(1, k)]                     # nothing written after "al-mustaqim"
        ws = stream(heard, 18, ayah(28, 76), ayah(28, 77))
        end = len(heard) - 1
        got = P.settle(ws, P.align(M, [w["w"] for w in ws]), M)
        self.assertEqual([int(M.surah[got[k]]) for k in (0, end, end + 4, len(ws) - 1)], [1, 1, 28, 28])
        self.assertFalse(any(p >= 0 and M.surah[p] == 1 for p in got[end + 1:]))
        self.assertGreater(ws[end]["over"], ws[end]["e"] + 2)
        self.assertLess(ws[end]["over"], ws[end + 1]["s"])

    def cut(self, ws, quiet=()):
        """Sections of a made-up recording: sound wherever there are words, and in the given extra spans."""
        rng, x = np.random.default_rng(0), np.zeros(int((ws[-1]["e"] + 5) * 16000), np.float32)
        for s, e in [(w["s"], w["e"]) for w in ws] + list(quiet):
            x[int(s * 16000):int(e * 16000)] = rng.normal(0, .1, int(e * 16000) - int(s * 16000))
        with mock.patch.object(engine, "decode", lambda p: x), mock.patch.object(P, "tools", lambda: (M, None)):
            return P.analyse("x", words=ws)["sections"]

    def test_repeated_end_of_fatiha_is_not_the_surah(self):
        fatiha = [w for k in range(2, 8) for w in ayah(1, k)]
        ws = stream(fatiha[:-2], 3, fatiha[-5:], 4, *[ayah(99, k, 4 if k == 1 else 0) for k in range(1, 9)], 1, "الله اكبر", 5)
        got = self.cut(ws)
        first = next(w["s"] for w in ws if P.fold(w["w"]) == P.fold("زلزلت")) - 0.6
        self.assertEqual([s["fatiha"] for s in got], [True, False])
        self.assertAlmostEqual(got[1]["start"], first - P.LEAD, delta=0.2)

    def test_badly_heard_end_of_fatiha_is_not_the_surah(self):
        fatiha = [w for k in range(2, 7) for w in ayah(1, k)]                 # as written in one recording
        ws = stream(fatiha, 8, "وإن المغضوب عليهم على طاغا فيهم سائيل", 6, ayah(17, 70), ayah(17, 71), ayah(17, 72), 1, "الله اكبر", 5)
        got = self.cut(ws)
        self.assertEqual((tuple(got[1]["from"]), len(got)), ((17, 70), 2))
        self.assertAlmostEqual(got[1]["start"], next(w["s"] for w in ws if w["w"] == ayah(17, 70)[0]) - P.LEAD, delta=0.2)

    def test_unheard_ayat_after_a_real_pause_are_kept(self):
        fatiha = [w for k in range(2, 8) for w in ayah(1, k)]
        ws = stream(fatiha, 28, ayah(27, 3), ayah(27, 4), ayah(27, 5), 1, "الله اكبر", 5)
        end = len(fatiha) * 0.6
        got = self.cut(ws, [(end + 6, end + 24)])                             # 18 s of reading without words, then a pause
        self.assertAlmostEqual(got[1]["start"], end + 6 - P.LEAD, delta=0.2)

    def test_ameen_written_as_the_first_word(self):
        ws = stream("ومن", 6, "يرغب عن ملة إبراهيم إلا من سفه نفسه")
        path = P.align(M, [w["w"] for w in ws])
        self.assertEqual(P.surely(list(range(len(ws))), ws, path, M), ws[1]["s"])
        ws = stream("يس", 6, ayah(36, 2), ayah(36, 3), ayah(36, 4))
        path = P.align(M, [w["w"] for w in ws])
        run = [i for i, p in enumerate(path) if p >= 0]
        self.assertEqual(P.surely(run, ws, path, M), ws[run[0]]["s"])

    def test_short_sound_then_long_quiet_is_ameen(self):
        noise = lambda s, on: (np.random.default_rng(1).normal(0, .1 if on else 1e-5, int(s * 16000))).astype(np.float32)
        level = np.median(P.loudness(noise(5, True)))
        x = np.concatenate([noise(s, on) for s, on in ((2, True), (5, False), (12, True))])
        self.assertAlmostEqual(P.after_ameen(x, level, 0.0), 7 - P.LEAD, delta=0.15)
        x = np.concatenate([noise(s, on) for s, on in ((2, True), (2, False), (12, True))])      # an ordinary pause
        self.assertEqual(P.after_ameen(x, level, 0.0), 0.0)

    def test_repeat_is_followed(self):
        a = ayah(5, 82)
        q, r = runs(stream(a[:12], a[6:]))
        self.assertEqual(len(r), 1)
        self.assertEqual([M.ref[p][2] for p in q], list(range(12)) + list(range(6, len(a))))

    def test_fatiha_is_found_through_poor_sound(self):
        # As the recogniser really wrote two of them, from a phone far from the imam.
        a = "فمن لا يوم عليه من فرم الوحيين ليدعوا ولياد يستعيهم إذ نصاق مسبين صاق الذي أعد عليهم ويلم الله عليه والطالين"
        b = "فمن لا ير بالعاميه فومن رحميه فليوم الدين يا لعوا وليا لسعيق إذ نصرى ومسليم صرقة من عليهم وإن أرضوا عليه ويقارا منذارا"
        ws = stream(a, 5, ayah(79, 1, 4), *[ayah(79, k) for k in range(2, 20)], 1, "الله", 9, b, 5, ayah(81, 1, 4), ayah(81, 2))
        self.assertEqual([(ws[x]["w"], ws[y]["w"]) for x, y in P.find_fatihas(ws, M)][0][0], "فمن")
        self.assertEqual(len(P.find_fatihas(ws, M)), 2)

    def test_other_reading_is_not_taken_for_fatiha(self):
        for s in (2, 19, 36, 55):
            ws = stream([w for w, r in zip(M.words, M.ref) if r[0] == s and r[2] >= (4 if r[1] == 1 else 0)][:1500])
            self.assertEqual(P.find_fatihas(ws, M), [], s)

    def test_lone_allah_is_a_takbir_but_an_ayah_is_not(self):
        ws = stream(ayah(47, 2), 1, "الله", 5)
        P.settle(ws, align(M, [w["w"] for w in ws]), M)
        self.assertTrue(ws[-1].get("call"))
        ws = stream(ayah(112, 1, 4), 1, ayah(112, 2), 3, ayah(112, 3), ayah(112, 4))
        P.settle(ws, align(M, [w["w"] for w in ws]), M)
        self.assertFalse(any(w.get("call") for w in ws))

    def test_long_stream_crosses_blocks(self):
        words = [w for w, r in zip(M.words, M.ref) if r[0] == 12]
        q = align(M, words)
        first = M.ref.index((12, 1, 0))
        self.assertEqual(q, list(range(first, first + len(words))))


class Skipping(unittest.TestCase):
    """Middles of long reading are not heard, but only when nothing can be hidden there."""

    def reading(self, first, last, start=0.0):
        a, b = M.ref.index((*first, 0)), M.ref.index((*last, 0))
        ws = []
        for k in range(a, b):
            n = 0.12 * len(P.fold(M.words[k]))
            ws.append({"w": M.words[k], "s": start, "e": start + n, "p": 1.0})
            start += n
        return ws

    def ends(self, ws, lo, hi):
        ws = [w for w in ws if w["e"] <= lo or w["s"] >= hi]
        return ws, align(M, [w["w"] for w in ws])

    def test_middle_of_one_reading_is_bridged(self):
        ws, q = self.ends(self.reading((18, 1), (18, 60)), 40, 200)
        fill = P.bridge(ws, q, M, 40, 200)
        ps = [p for _, p in fill]
        self.assertEqual(ps, list(range(ps[0], ps[0] + len(ps))))
        self.assertGreater(len(ps), 100)
        self.assertTrue(all(40 <= w["s"] and w["e"] <= 200 for w, _ in fill))

    def test_hidden_ruku_or_another_surah_is_not_bridged(self):
        one = self.reading((18, 1), (18, 40))
        late = [w if w["s"] < 60 else {**w, "s": w["s"] + 100, "e": w["e"] + 100} for w in one]
        ws, q = self.ends(late, 40, 220)
        self.assertIsNone(P.bridge(ws, q, M, 40, 220))
        other = one[:80] + [{**w, "s": w["s"] + 200, "e": w["e"] + 200} for w in self.reading((2, 100), (2, 110))]
        ws, q = self.ends(other, one[79]["e"], 200)
        self.assertIsNone(P.bridge(ws, q, M, one[79]["e"], 200))

    def test_only_unbroken_sound_has_a_middle(self):
        parts = [(k, k + 400) for k in range(0, 6000, 400)]        # 20 s clips over 300 s
        db = np.full(6000, -20.0)
        self.assertEqual(sum(map(len, P.middles(parts, db, -18))), 11)
        db[2900:3000] = -60                                         # a rest of 5 s, as in ruku
        self.assertTrue(all(not (a < 3000 + 500 and b > 2900 - 500) for g in P.middles(parts, db, -18) for a, b in g))


class Naming(unittest.TestCase):
    def test_only_numbers_are_replaced(self):
        for n in ("Voice 003", "Voice 117-1", "REC٢٠١٩٠٦", "20240101_1200", "تسجيل 12"):
            self.assertTrue(P.NUMBERED.fullmatch(n), n)
        for n in ("الانفال ٣", "تراويح ليلة ١١ (١)", "ز", "صلاة العشاء ٢٤ ربيع آخر", "المايك"):
            self.assertFalse(P.NUMBERED.fullmatch(n), n)

    def test_name_tells_the_surahs(self):
        s = lambda a, b, **k: {"from": a, "to": b, "keep": True, "clear": 0.9, **k}

        def name(*ss, stray=(), kin=False):
            t, words = 0, []
            for x in ss:
                x["start"] = t
                qs = [q for q, r in enumerate(M.ref) if x["from"] <= r[:2] <= x["to"]]
                for q in [*(q for q, r in enumerate(M.ref) if r in stray), *qs]:
                    words.append({"w": M.words[q], "s": t, "e": t + 1, "q": q, "kin": kin})
                    t += 1
                x["end"] = t
            return P.surah_name({"sections": ss, "words": words}, M)

        self.assertEqual(name(s((2, 194), (2, 203)), stray=[(73, 1, 0), (73, 2, 1), (74, 1, 0)]), "البقرة من 194 إلى 203")
        self.assertEqual(name(s((8, 15), (8, 23)), s((8, 24), (8, 29))), "الأنفال من 15 إلى 29")
        self.assertEqual(name(s((53, 1), (54, 1)), stray=[(2, 1, 4)]), "النجم")
        self.assertEqual(name(s((51, 1), (52, 20)), s((52, 21), (52, 49))), "الذاريات والطور")
        self.assertEqual(name(s((78, 1), (82, 19)), s((83, 1), (86, 17))), "من النبأ إلى الطارق")
        self.assertIsNone(name(s((8, 15), (8, 23), clear=0.4)))
        self.assertEqual(name(s((8, 15), (8, 23), clear=0.4), kin=True), "الأنفال من 15 إلى 23")
        self.assertIsNone(name(s((8, 15), (8, 23), keep=False)))

    def test_file_is_renamed_and_never_over_another(self):
        with tempfile.TemporaryDirectory() as d:
            old, other = Path(d) / "Voice 1.mp3", Path(d) / "النجم.mp3"
            old.write_text("old"), other.write_text("other")
            j = {"id": "a", "name": "Voice 1.m4a", "root": d, "path": "x", "target": str(old), "saved": True}
            data = {"sections": [{"start": 0, "end": 9, "from": (53, 1), "to": (53, 62), "keep": True, "clear": 1}],
                    "words": [{"w": M.words[q], "s": 0, "e": 1, "q": q} for q, r in enumerate(M.ref) if r[0] == 53]}
            write = lambda src, keep, target: target.write_text("new")
            with mock.patch.object(app, "jobs", {"a": j}), mock.patch.object(P, "export", write), \
                    mock.patch.object(P, "tools", lambda: (M, None)):
                for _ in range(2):
                    self.assertEqual(app.export(j, data).name, "النجم (2).mp3")
            self.assertEqual((old.exists(), other.read_text()), (False, "other"))


class Cutting(unittest.TestCase):
    def test_export_keeps_only_chosen_parts(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.wav", Path(d) / "out.mp3"
            t = np.arange(48000 * 12) / 48000
            f = np.where(t < 4, 300, np.where(t < 8, 1000, 3000))
            x = (np.sin(2 * np.pi * f * t) * 9000).astype(np.int16)
            with wave.open(str(src), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes(x.tobytes())
            before = src.read_bytes()
            n = P.export(src, [{"start": 1, "end": 3}, {"start": 9, "end": 11}], dst)
            self.assertAlmostEqual(n, 4.0, delta=0.05)              # back to back, nothing between
            y = engine.decode(dst)
            self.assertAlmostEqual(len(y) / 16000, 4.0, delta=0.15)
            power = lambda hz, a: abs(np.fft.rfft(a)[int(hz * len(a) / 16000)])
            self.assertGreater(power(300, y[8000:24000]), 50 * power(3000, y[8000:24000]))
            self.assertGreater(power(3000, y[40000:56000]), 50 * power(300, y[40000:56000]))
            self.assertLess(power(1000, y), power(300, y) / 20)
            self.assertEqual(src.read_bytes(), before)

    def sound(self, *parts):
        """parts: (seconds, loudness)"""
        rng = np.random.default_rng(0)
        return np.concatenate([rng.normal(0, v, int(s * 16000)) for s, v in parts]).astype(np.float32)

    def test_takbir_is_cut_and_a_short_last_word_is_not(self):
        x = self.sound((10, .1), (1, .002), (1.2, .1), (6, .002))       # reading, pause, takbir, ruku
        cut = lambda reading: P.ending(x, -20, 11.8, 18, 18, True, lambda s, e: reading)
        self.assertAlmostEqual(cut(False), 10 + P.TAIL, delta=0.1)
        self.assertAlmostEqual(cut(True), 12.2 + P.TAIL, delta=0.1)

    def test_start_skips_ameen_and_its_silence(self):
        x = self.sound((5, .1), (.6, .002), (2, .1), (4, .002), (5, .1))  # fatiha, ameen, wait, surah
        self.assertAlmostEqual(P.opening(x, -20, 12, 12.5, 5, True), 11.6 - P.LEAD, delta=0.1)

    def test_sections_are_checked(self):
        s = lambda a, b: {"start": a, "end": b, "keep": True}
        self.assertEqual(clean([s(5, 99), s(-3, 4)], 10), [s(0, 4), s(5, 10)])
        with self.assertRaises(ValueError):
            clean([s(0, 6), s(5, 9)], 10)


if __name__ == "__main__":
    unittest.main()
