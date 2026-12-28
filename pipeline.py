"""Recording -> recitation sections -> exported file."""
import json
import re
import threading
from collections import Counter
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

import effects
import engine
from engine import RATE
from matcher import SURAHS, Mushaf, align, fold

HOP = 800                      # 50 ms energy frames
_mushaf = _model = None
_setup, _hearing = threading.Lock(), threading.Lock()


def tools():
    global _mushaf, _model
    with _setup:
        if _mushaf is None:
            _mushaf = Mushaf()
        if _model is None:
            _model = engine.load_model()
    return _mushaf, _model


def loudness(x):
    n = len(x) // HOP
    if not n:
        return np.full(1, -90.0)
    e = (x[:n * HOP].reshape(n, HOP) ** 2).mean(1)
    return 10 * np.log10(e + 1e-9)


def chunks(db, lo=14.0, hi=27.0):
    """Cut at the deepest dip between lo and hi seconds, so words are rarely split."""
    smooth = np.convolve(db, np.ones(7) / 7, "same")
    per = RATE / HOP
    out, a, n = [], 0, len(db)
    while n - a > hi * per:
        i, j = int(a + lo * per), int(a + hi * per)
        b = i + int(smooth[i:j].argmin())
        out.append((a, b))
        a = b
    out.append((a, n))
    return out


def listen(x, db, progress):
    """Words of the recording and their places in the mushaf.

    Long unbroken reading holds nothing to cut, so only its two ends are heard. Where they do not
    prove to be one reading, the middle is heard as well.
    """
    m, _ = tools()
    loud = np.percentile(db, 80)
    parts = [(a, b) for a, b in chunks(db) if np.percentile(db[a:b], 90) > loud - 22]
    inner = middles(parts, db, loud)
    total, done = len(parts), [0]

    def tick(n):
        done[0] += n
        progress(min(1.0, done[0] / total))

    skipped = {p for group in inner for p in group}
    words, path, fills = [], [], []
    now = [p for p in parts if p not in skipped]
    for tries in range(4):
        if now:
            words = sorted(words + heard_words(hear(x, db, now, tick), db, loud), key=lambda w: w["s"])
            path = align(m, [w["w"] for w in words])
        left, now = [], []
        for group in inner:
            fill = bridge(words, path, m, group[0][0] * HOP / RATE, group[-1][1] * HOP / RATE)
            if fill:
                fills.append(fill)
                tick(len(group))
            elif tries < 2 and len(group) > 3:         # hear a little more of each end and try again
                now += [group[0], group[-1]]
                left.append(group[1:-1])
            else:
                now += group
        inner = left
        if not now:
            break
    for fill in fills:
        at = next((i for i, w in enumerate(words) if w["s"] >= fill[0][0]["s"]), len(words))
        words[at:at] = [w for w, _ in fill]
        path[at:at] = [p for _, p in fill]
    return words, path


def hear(x, db, parts, tick):
    _, model = tools()

    def unstick(a, b):
        """The model got stuck repeating one word: take the clip in two halves, repeats barred."""
        c = a + (b - a) // 3 + int(db[a + (b - a) // 3:b - (b - a) // 3].argmin())
        one, two = engine.recognise(model, [x[a * HOP:c * HOP], x[c * HOP:b * HOP]], no_loops=True)
        shift = (c - a) * HOP / RATE
        return [w for w in one if w["s"] < shift] + [{**w, "s": w["s"] + shift, "e": w["e"] + shift} for w in two]

    def some(group):
        found = []
        for (a, b), ws in zip(group, engine.recognise(model, [x[a * HOP:b * HOP] for a, b in group])):
            if looping(ws) and b - a > 60:
                ws = unstick(a, b)
            t0, limit = a * HOP / RATE, (b - a) * HOP / RATE
            found += [{**w, "s": w["s"] + t0, "e": min(w["e"], limit) + t0} for w in ws if w["s"] < limit - 0.05]
        tick(len(group))
        return found

    with _hearing, ThreadPoolExecutor(2) as pool:      # hearing fills the processor: one recording at a time
        return [w for ws in pool.map(some, [parts[i:i + 4] for i in range(0, len(parts), 4)]) for w in ws]


ENDS, REST = 25, 3             # seconds heard at each end of a long unbroken stretch


def middles(parts, db, loud):
    """Groups of neighbouring clips well inside sound that never rests for REST seconds, as ruku always does."""
    per = RATE / HOP
    on = np.flatnonzero(np.convolve(db, np.ones(5) / 5, "same") > loud - 14)
    if not len(on):
        return []
    breaks = np.flatnonzero(np.diff(on) > REST * per)
    stretches = list(zip(on[np.r_[0, breaks + 1]], on[np.r_[breaks, len(on) - 1]]))
    groups = []
    for s, e in stretches:
        inside = [(a, b) for a, b in parts if a >= s + ENDS * per and b <= e - ENDS * per]
        if len(inside) >= 2:
            groups.append(inside)
    return groups


def bridge(words, path, m, a, b):
    """The mushaf words between two heard ends, or None unless order and pace show one reading."""
    sure = [i for i, p in enumerate(path) if p >= 0 and m.similarity(words[i]["w"], p) >= 0.7]
    left = [i for i in sure if a - ENDS - 20 < words[i]["s"] < a][-12:]
    right = [i for i in sure if b <= words[i]["s"] < b + ENDS + 20][:12]
    if min(len(left), len(right)) < 6:
        return None
    ps = [path[i] for i in left + right]
    if ps != sorted(ps) or m.surah[ps[0]] == 1 or max(ps[len(left) - 1] - ps[0], ps[-1] - ps[len(left)]) > 60:
        return None
    size = lambda p, q: sum(len(fold(w)) for w in m.words[p:q])
    pace = [(words[g[-1]]["e"] - words[g[0]]["s"]) / size(path[g[0]], path[g[-1]] + 1) for g in (left, right)]
    p, q, t0, t1 = path[left[-1]] + 1, path[right[0]], words[left[-1]]["e"], words[right[0]]["s"]
    due = size(p, q) * sum(pace) / 2
    # A ruku, sujud and Fatiha hidden in there would add well over 80 s.
    if q - p < 10 or not 0.65 * due < t1 - t0 < due + min(0.6 * due, 80):
        return None
    out, each = [], (t1 - t0) / size(p, q)
    for k in range(p, q):
        n = len(fold(m.words[k])) * each
        if a <= t0 and t0 + n <= b:
            out.append(({"w": m.words[k], "s": t0, "e": t0 + n, "p": 0.0}, k))
        t0 += n
    return out


def looping(ws):
    same = 1
    for p, q in zip(ws, ws[1:]):
        same = same + 1 if fold(p["w"]) == fold(q["w"]) else 1
        if same >= 4:
            return True
    return False


def heard_words(words, db, loud):
    """Trim each word to its sound, and drop words the model imagined in silence."""
    per, out = RATE / HOP, []
    for w in words:
        i, j = int(w["s"] * per), max(int(w["e"] * per), int(w["s"] * per) + 1)
        on = np.flatnonzero(db[i:j] > loud - 16)
        if len(on):                # a word is one stretch of sound: its time may have run into a long silence
            on = max(np.split(on, np.flatnonzero(np.diff(on) > per) + 1), key=len)
        if len(on) >= 2 and fold(w["w"]):
            out.append({**w, "s": max(w["s"], (i + on[0]) / per), "e": min(w["e"], (i + on[-1] + 1) / per)})
    return out


def mark_rests(words, db):
    """How long it is really quiet before each word. The model may write nothing for a while over loud reading."""
    low, per = db < np.percentile(db, 80) - 14, RATE / HOP
    for p, w in zip([None, *words], words):
        gap = w["s"] - p["e"] if p else w["s"]
        if gap > 1:
            quiet = low[int((w["s"] - gap) * per):int(w["s"] * per)].sum()
            gap = min(gap, float(quiet) / per)
        w["rest"] = gap


def rest(words, i):
    """Quiet between word i - 1 and word i."""
    return words[i].get("rest", words[i]["s"] - words[i - 1]["e"]) if i else 0.0


def is_ritual(words, i):
    """Takbir, tasmee', tasleem and the like, allowing for a letter heard wrong.

    Judged by the phrase: "sami'a Allahu", "rabbana" and "subhana" alone are also Quran.
    """
    at = lambda k: fold(words[k]["w"]) if 0 <= k < len(words) else ""
    f, before, after = at(i), at(i - 1), at(i + 1)
    if f in ("امين", "التحيات", "استووا") or words[i].get("call"):
        return True
    big = lambda w: w.startswith("اك") and len(w) <= 6
    if big(f) and before.endswith("الله") and "ذكر" not in at(i - 2) or f.endswith("الله") and big(after) and "ذكر" not in before:
        return True                # but not "wa la-dhikru Allahi akbar", 29:45
    if f.startswith("حم") and before == "لمن":
        return True
    if f in ("سمع", "سمعا", "سميع") and (at(i + 2) == "لمن" or after == "الله" and at(i + 2) == "من"):
        return True
    return (f == "ربنا" and after.startswith("ولك")) or (f == "السلام" and after.startswith("عليك")) \
        or (f == "سبحان" and after == "ربي")


def find_fatihas(words, m):
    """Where Al-Fatiha is recited: [(first word, last word)].

    Compared letter by letter as one long string, which holds up when the sound is so poor that
    hardly a word comes out right. Real ones measured 0.42 to 0.94; other reading stays under 0.40.
    """
    target = np.array([ord(c) for w, r in zip(m.words, m.ref) if r[0] == 1 and r[1] > 1 for c in fold(w)])
    chars = [(ord(c), i) for i, w in enumerate(words) for c in fold(w["w"])]
    n, at = len(target), np.arange(len(target) + 1)
    cost, begin, ends = at.astype(float), np.zeros(n + 1, int), []
    for k, (c, _) in enumerate(chars):
        swap, more = cost[:-1] + (target != c), cost[1:] + 1
        v = np.concatenate([[0.0], np.minimum(swap, more)])
        b = np.concatenate([[k + 1], np.where(swap <= more, begin[:-1], begin[1:])])
        low = np.minimum.accumulate(v - at)
        cost, begin = low + at, b[np.maximum.accumulate(np.where(v - at == low, at, 0))]
        ends.append((1 - cost[-1] / n, int(begin[-1])))
    score, spans = np.array([s for s, _ in ends]), []
    while len(score) and score.max() > 0.405:
        k = int(score.argmax())
        a, b = chars[ends[k][1]][1], chars[k][1]
        score[max(0, ends[k][1] - 60):k + 100] = -1
        if 12 < words[b]["e"] - words[a]["s"] < 100:
            spans.append((a, b))
    return sorted(spans)


def fatiha_end(words, a, b, m):
    """(last word, time) where Al-Fatiha a..b is really over.

    The model sometimes writes nothing after "ihdina s-sirata l-mustaqim", and the letters still
    missing are then made up from the first words of the surah. So look for a word after which the
    time is long enough for the missing letters at this reciter's pace, and whose following words
    hardly help to complete Al-Fatiha.
    """
    target = np.array([ord(c) for w, r in zip(m.words, m.ref) if r[0] == 1 and r[1] > 1 for c in fold(w)])
    last, n, at = m.ref.index((2, 1, 0)) - 1, len(target), np.arange(len(target) + 1)
    cost, table = at.astype(float), []
    for w in words[a:b + 1]:
        for c in fold(w["w"]):
            v = np.concatenate([[cost[0] + 1], np.minimum(cost[:-1] + (target != ord(c)), cost[1:] + 1)])
            cost = np.minimum.accumulate(v - at) + at
        table.append(cost)

    def left(k):
        """Letters of Al-Fatiha still to come after word k, and the time they need."""
        if m.similarity(words[k]["w"], last) >= 0.7:
            return 0, 0.0
        c = table[k - a]
        done = int(np.flatnonzero(c <= c.min() + 3)[-1])
        return n - done, (n - done) * (words[k]["s"] - words[a]["s"]) / max(40, done)

    for k in range((a + b) // 2, b):
        wait = words[k + 1]["s"] - words[k]["s"]
        if wait < 2.5 or any(m.similarity(w["w"], last) >= 0.8 and w["s"] - words[k]["s"] < 15 for w in words[k + 1:b + 1]):
            continue               # its last word is still to come: the reciter waited, or said a part again
        gain = (table[k - a][-1] - table[-1][-1]) / max(1, sum(len(fold(w["w"])) for w in words[k + 1:b + 1]))
        letters, need = left(k)
        if gain < (0.8 if wait > 12 else 0.62 if letters > 12 else 0.45) \
                and (wait >= 0.6 * need or wait > 12 and gain < 0.5):
            b = k
            break
    letters, need = left(b)
    over = words[b]["s"] + 0.8 * need if letters > 12 else 0.0
    return b, min(over, words[b + 1]["s"] - 1) if b + 1 < len(words) else over


def unheard_tail(words, path, b, m):
    """Last word of Al-Fatiha where b is too early: "ghayri l-maghdubi 'alayhim" is still being said after it."""
    last = m.ref.index((2, 1, 0)) - 1
    if m.similarity(words[b]["w"], last) >= 0.7:
        return None
    tail = [last - 3, last - 2] + ([last - 8] if m.similarity(words[b]["w"], last - 9) >= 0.6 else [])
    known = lambda i: path[i] >= 0 and (path[i + 1] == path[i] + 1 or path[i - 1] == path[i] - 1)
    near = range(b + 1, min(b + 5, len(words) - 1))
    if not any(words[i]["s"] - words[b]["e"] < 12 and not known(i) and max(m.similarity(words[i]["w"], p) for p in tail) >= 0.7 for i in near):
        return None
    for k in range(near[0], min(b + 13, len(words) - 1)):
        if words[k]["e"] - words[b]["e"] > 30:
            break
        if words[k + 1]["s"] - words[k]["e"] > 2.5 and k > b + 1:
            return k
    return None


def mark_calls(words, path, m):
    """Takbirs written as "Allah" alone, or "Allah" and one wrong word, between two pauses."""
    name = lambda i: fold(words[i]["w"])
    rest = lambda i: i + 1 >= len(words) or words[i + 1]["s"] - words[i]["e"] > 2 or name(i + 1) == "سمع"
    for w in words:
        w.pop("call", None)
    for i in range(len(words)):
        if name(i) == "الله" and (i == 0 or words[i]["s"] - words[i - 1]["e"] > 0.35):
            if rest(i):
                words[i]["call"] = True
            elif rest(i + 1) and not (0 <= path[i] == path[i + 1] - 1 and m.similarity(words[i + 1]["w"], path[i + 1]) >= 0.6):
                words[i]["call"] = words[i + 1]["call"] = True


def lone_calls(words):
    """Short phrases naming Allah with silence around them: the calls between postures of a prayer."""
    phrases = [[]]
    for i, w in enumerate(words):
        if i and w["s"] - words[i - 1]["e"] > 4:
            phrases.append([])
        phrases[-1].append(fold(w["w"]))
    return sum(len(p) <= 5 and any(w.endswith("الله") for w in p) for p in phrases)


def lone_ends(words, path, m):
    """Ends of Al-Fatiha whose beginning was too badly heard to find: [(first word that fits, last word)].

    "wa la d-dallin" is said nowhere else in the Quran, so what follows it is the surah."""
    last, ends = m.ref.index((2, 1, 0)) - 1, []
    text = [(ord(c), q) for q in range(last, 3, -1) for c in fold(m.words[q])[::-1]]
    for i in range(3, len(words)):
        if 0 <= path[i] <= last or m.similarity(words[i]["w"], last) < 0.8 or fold(words[i - 1]["w"]) not in ("ولا", "لا") \
                or max(m.similarity(words[k]["w"], last - 2) for k in range(max(0, i - 6), i - 1)) < 0.7:
            continue
        near = [k for k in range(i, max(-1, i - 40), -1) if words[i]["s"] - words[k]["s"] < 60 and not 0 <= path[k] <= last]
        said = [(ord(c), k) for k in near for c in fold(words[k]["w"])[::-1]]
        score, _, used = go_on([c for c, _ in said], np.array([c for c, _ in text]))
        if score >= KIN:
            ends.append((said[used - 1][1], i))
    return ends


def settle(words, path, m):
    """Correct the word-by-word match with what is known of a prayer: its takbirs and Fatihas."""
    mark_calls(words, path, m)
    for w in words:
        w.pop("over", None), w.pop("tail", None)
    last = m.ref.index((2, 1, 0)) - 1
    path = [p if p > last and not words[i].get("call") else -1 for i, p in enumerate(path)]
    for a, b in find_fatihas(words, m):
        whole = b
        b, over = fatiha_end(words, a, b, m)
        for i in range((a + b) // 2, b if b == whole else 0):      # it may have run on into the surah
            if words[i + 1]["s"] - words[i]["e"] > 1.5 and sum(p >= 0 for p in path[i + 1:b + 1]) >= (b - i) * 0.7:
                b, over = i, 0.0
                break
        for i in range(b + 1, min(b + 5, len(words))):   # or stopped short of its last word
            if words[i]["s"] - words[b]["e"] < 10 and m.similarity(words[i]["w"], last) >= 0.7:
                b, over = i, 0.0
        k = unheard_tail(words, path, b, m)
        if k:
            b, over = k, min(words[k]["e"] + 3, words[k + 1]["s"] - 1)
        words[b]["over"], words[b]["tail"] = over, bool(k)
        for i in range(a, b + 1):
            path[i] = 4 + round((last - 4) * (i - a) / max(1, b - a))
    for a, b in lone_ends(words, path, m):
        words[b].update(over=0.0, tail=False)
        for i in range(a, b + 1):
            path[i] = max(4, last - (b - i))
    return path


def find_runs(words, path, m):
    """Group matched words into sections. Each is a list of word indexes."""
    runs, cur = [], []
    for i, p in enumerate(path):
        if p < 0:
            continue
        if cur:
            q = path[cur[-1]]
            between = range(cur[-1] + 1, i)
            gap = words[i]["s"] - words[cur[-1]]["e"]
            split = (m.surah[p] == 1) != (m.surah[q] == 1)
            if split or gap > 12 and m.surah[p] != 1 or any(is_ritual(words, k) for k in between):
                runs.append(cur)
                cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    good = []
    for r in runs:
        if m.surah[path[r[0]]] == 1:
            good.append(r)
            continue
        sims = [m.similarity(words[i]["w"], path[i]) for i in r]
        sims = [max(s, 0.7) if words[i].get("kin") else s for i, s in zip(r, sims)]
        strong = sum(s >= 0.7 for s in sims)
        letters = sum(len(fold(words[i]["w"])) for i, s in zip(r, sims) if s >= 0.7)
        if strong >= 4 and letters >= 16 and strong / len(r) >= 0.4:
            good.append(r)
    return good


KIN, KIN_WORDS, KIN_REST = 8.0, 250, 8.0


def go_on(said, text):
    """How well the letters heard run along the text from its very start: (score, for each letter its place, letters used).

    A right letter is worth 1, a wrong one costs 0.8 and one too many or missing 0.7. Where the ayat are the ones really
    being read, however badly heard, this climbs (15 to 150 were measured); elsewhere in the mushaf it stays under 4.
    """
    at = np.arange(len(text) + 1) * 0.7
    row, places, best = -at, [], (0.0, 0)
    for k, c in enumerate(said):
        v = np.concatenate([[row[0] - 0.7], np.maximum(row[:-1] + np.where(text == c, 1, -0.8), row[1:] - 0.7)])
        row = np.maximum.accumulate(v + at) - at
        places.append(int(row.argmax()))
        if row[places[-1]] > best[0]:
            best = float(row[places[-1]]), k + 1
    return best[0], places, best[1]


def trace(words, path, m, walk, near, p):
    """Give the words of walk, taken in order, their places among the text words near, as far as their letters go
    along. Returns how many steps that was, less one, or None where they are something else."""
    step = 1 if walk[-1] > walk[0] else -1
    said = [(ord(c), n) for n, k in enumerate(walk) for c in fold(words[k]["w"])[::step]]
    text = [(c, q) for q in near for c in m.letters[m.upto[q]:m.upto[q + 1]][::step]]
    score, places, used = go_on([c for c, _ in said], np.array([c for c, _ in text]))
    if score < KIN:
        return None
    to = [text[max(0, x - 1)][1] for x in places[:used]]
    for (_, n), q in zip(said, to):
        p = max(p, min(q, to[-1])) if step > 0 else min(p, max(q, to[-1]))
        path[walk[n]], words[walk[n]]["kin"] = p, True
    return said[used - 1][1]


LOST_WORDS, LOOKS = 50, 12


def add_lost(runs, words, path, m):
    """Look for reading so badly heard that not one ayah of it was found word by word.

    Every stretch left out is searched for near the readings beside it, and a dozen clips of what remains
    in the whole mushaf. Talk scores up to 15 there and up to 20 now and then; reading 22 to 50."""
    held, stretches, cur = {k for r in runs for k in range(r[0], r[-1] + 1)}, [], []
    for k in range(len(words) + 1):
        out = k == len(words) or k in held or is_ritual(words, k)
        if cur and (out or rest(words, k) > KIN_REST):
            stretches.append(cur)
            cur = []
        if not out:
            cur.append(k)
    clips = [s[a:a + LOST_WORDS] for s in stretches for a in range(0, max(1, len(s) - LOST_WORDS // 2), LOST_WORDS) if len(s) >= LOST_WORDS // 2]
    found, rest_of = False, []

    def look(clip, lo, hi, enough, margin):
        said = [(ord(c), k) for k in clip for c in fold(words[k]["w"])]
        score, other, k, p = m.seek([c for c, _ in said], lo, hi)
        if score < enough or score - other < margin or m.surah[p] == 1:
            return False
        walk = [n for n in clip if n <= said[k][1]][::-1]
        return len(walk) > 3 and trace(words, path, m, walk, [q for q in range(p, max(-1, p - 4 * LOST_WORDS), -1) if m.surah[q] != 1], p) is not None

    for clip in clips:
        beside = [m.surah[path[r[0]]] for r in (max((r for r in runs if r[0] < clip[0]), default=None, key=lambda r: r[0]),
                                                min((r for r in runs if r[0] > clip[0]), default=None, key=lambda r: r[0])) if r]
        near = [int(s) for s in beside if s != 1]
        if near and max(near) - min(near) < 4:
            lo, hi = np.flatnonzero((m.surah >= max(2, min(near) - 1)) & (m.surah <= max(near) + 1))[[0, -1]]
            if look(clip, int(lo), int(hi) + 1, 16, 5):
                found = True
                continue
        rest_of.append(clip)
    for n in sorted({int(v) for v in np.linspace(0, len(rest_of) - 1, min(LOOKS, len(rest_of)))}):
        found = look(rest_of[n], 0, None, 22, 7) or found
    return find_runs(words, path, m) if found else runs


def add_kin(runs, words, path, m):
    """Follow each reading over badly heard words around it, as long as their letters go along the mushaf.

    Word by word such words match nothing, and the ayat would be cut out of the reading."""
    home = {i: n for n, r in enumerate(runs) for i in range(r[0], r[-1] + 1)}
    for r in runs:
        if m.surah[path[r[0]]] == 1:
            continue
        for step, i in ((1, r[-1]), (-1, r[0])):
            p = path[i]
            while True:
                walk, k = [], i
                while len(walk) < KIN_WORDS and 0 <= k + step < len(words) and k + step not in home \
                        and not is_ritual(words, k + step) and rest(words, max(k, k + step)) <= KIN_REST:
                    k += step
                    walk.append(k)
                near = [q for q in range(p + step, p + step * (len(walk) * 5 // 2 + 40), step) if 0 <= q < len(m.words) and m.surah[q] != 1]
                last = trace(words, path, m, walk, near, p) if len(walk) > 2 and near else None
                if last is None:
                    break
                home.update((k, -1) for k in walk[:last + 1])
                i, p = walk[last], path[walk[last]]
                if last < 0.8 * KIN_WORDS:
                    break
    return add_paced(find_runs(words, path, m), words, path, m)


SAID_WORDS, SAID_BY = 40, 1.5


def goes_along(words, between, p, q, m):
    """How much better the words heard fit the ayat from p to q than other places in the mushaf.

    Taken 40 words at a time, at the place each piece would have. Reading that was hardly understood still gives
    2.3 to 13 on average, and talk between two quoted ayat 0.7 at most. None where there is too little to tell."""
    if len(between) <= SAID_WORDS:
        return None
    gains, size = [], 4 * SAID_WORDS
    for a in range(0, len(between), SAID_WORDS):
        ks = [k for k in between[a:a + SAID_WORDS] if not is_ritual(words, k)]
        said = [ord(c) for k in ks for c in fold(words[k]["w"])]
        if len(ks) < 12:
            continue
        mid = p + (q - p) * (a + len(ks) // 2) // len(between)
        fits = [m.seek(said, lo, lo + size)[0] for lo in (max(0, min(mid - size // 2, len(m.words) - size)),
                                                         *((mid + far) % (len(m.words) - size) for far in (9000, 23000, 41000, 52000, 65000)))]
        gains.append(fits[0] - sum(fits[1:]) / 5)
    return sum(gains) / len(gains) if gains else None


def add_paced(runs, words, path, m):
    """Fill between two readings when the time between them is what the ayat between them need at this pace.

    So a long reading stays whole where its middle was hardly understood. Ruku and Al-Fatiha in between take
    far longer than the ayat left out, which are then none."""
    quran = lambda r: m.surah[path[r[0]]] != 1
    paces = [(words[r[-1]]["e"] - words[r[0]]["s"]) / (m.upto[path[r[-1]] + 1] - m.upto[path[r[0]]])
             for r in runs if len(r) >= 30 and quran(r) and path[r[-1]] - path[r[0]] > 20]
    paces = [v for v in paces if v > 0.04]                 # anything faster only jumps between quoted ayat
    if not paces:
        return runs
    pace, i, filled = float(np.median(paces)), 0, False
    while i < len(runs):
        a, step = runs[i][-1], 1
        for j in range(i + 1, len(runs)) if quran(runs[i]) else ():
            b = runs[j][0]
            if not quran(runs[j]):
                break
            p, q, between = path[a], path[b], range(a + 1, b)
            time = words[b]["s"] - words[a]["e"] - sum(g for k in range(a + 1, b + 1) if (g := rest(words, k)) > 6)
            due = (m.upto[q] - m.upto[p + 1]) * pace if q > p else 0
            if due > 2 and abs(time - due) < max(6, 0.2 * due) and \
                    (time < 45 if (gain := goes_along(words, between, p, q, m)) is None else gain >= SAID_BY):
                for k in between:
                    if words[k].get("call") and all(rest(words, n) < 8 for n in range(k + 1, min(k + 4, b + 1))):
                        words[k].pop("call")       # a word of the reading, not a takbir
                for k in between:
                    if is_ritual(words, k):
                        path[k] = -1
                    else:
                        share = (words[k]["s"] - words[a]["e"]) / (words[b]["s"] - words[a]["e"])
                        path[k], words[k]["kin"] = p + 1 + int((q - p - 1) * min(share, 0.999)) if q > p + 1 else p, True
                step, filled = j - i, True
                break
            if len(runs[j]) >= 40:
                break
        i += step
    return find_runs(words, path, m) if filled else runs


PAUSE, LONG_PAUSE = 2.5, 6.0


def add_short(runs, words, path, m):
    """A short surah after Al-Fatiha, too short or too poorly heard to be matched word by word."""
    out = []
    for n, r in enumerate(runs):
        out.append(r)
        if m.surah[path[r[0]]] != 1:
            continue
        stop = runs[n + 1][0] if n + 1 < len(runs) else len(words)
        a = r[-1] + 1
        while a < stop and is_ritual(words, a):
            a += 1
        b = a
        while b < stop and not is_ritual(words, b) and (b == a or rest(words, b) < 4):
            b += 1
        if b == stop < len(words) or b - a < 6 or words[a]["s"] - max(words[r[-1]]["e"], words[r[-1]].get("over", 0)) > 18 \
                or words[b - 1]["e"] - words[a]["s"] < 6:
            continue
        said = "".join(fold(w["w"]) for w in words[a:b])
        texts = {s: [k for k in np.flatnonzero(m.surah == s) if m.ref[k][1] > 1 or m.ref[k][2] >= 4] for s in range(87, 115)}
        alike = {s: SequenceMatcher(None, said, "".join(fold(m.words[k]) for k in ks), autojunk=False).ratio()
                 for s, ks in texts.items()}
        best = max(alike, key=alike.get)
        ks = texts[best]
        for i in range(a, b):
            path[i] = int(ks[round((len(ks) - 1) * (i - a) / (b - a - 1))])
        words[a]["unsure"] = alike[best] < 0.5
        out.append(list(range(a, b)))
    return out


def widen(run, words, path, m, lo, hi, after_fatiha=False, praying=True):
    """Take in badly heard words that belong to the reading.

    After Al-Fatiha, whatever is recited up to the takbir for ruku is Quran, even where the
    model could not follow it.
    """
    a, b = run[0], run[-1]
    s, y, i = m.ref[path[a]]
    if s == 1:
        return a, b
    if after_fatiha:
        need = 10 ** 6
    else:
        if y == 1 and s != 9 and i >= 4:
            i -= 4                 # the text file keeps the basmala inside ayah 1
        need = i + 1 if i else 0
    a = _reach(a, -1, lo, need, words, path)
    s, y, i = m.ref[path[b]]
    room = 10 ** 6 if praying else m.ayah_len[s, y] - i + 10
    return a, _reach(b, 1, hi, room, words, path)


def _reach(at, step, limit, room, words, path):
    """Walk outwards over unmatched words. Cross a longer pause only into more reading."""
    gap = lambda p, q: rest(words, max(p, q))
    free = lambda k: k != limit and 0 <= k < len(words) and path[k] < 0 and not is_ritual(words, k)
    while room and free(at + step):
        g = gap(at, at + step)
        if g > LONG_PAUSE:
            break
        if g > PAUSE:
            n, k = 1, at + step
            while n < 4 and free(k + step) and gap(k, k + step) <= PAUSE:
                n, k = n + 1, k + step
            if n < 4:
                break
        at += step
        room -= 1
    if step > 0 and at + 1 < len(words) and is_ritual(words, at + 1) and path[at] < 0 \
            and fold(words[at]["w"]).endswith("الله"):
        at -= 1                # the "Allahu" of a takbir
    return at


STEP = 400                     # 25 ms, for placing cuts
LEAD, TAIL = 0.12, 0.4         # kept before the first sound and after the last one


def utterances(x, a, b, level):
    """Pieces of sound between a and b, split where the voice drops: [(start, end, peak)]."""
    a = max(0.0, a)
    y = x[int(a * RATE):int(b * RATE)]
    n = len(y) // STEP
    if n < 5:
        return []
    d = 10 * np.log10((y[:n * STEP].reshape(n, STEP) ** 2).mean(1) + 1e-9)
    d = np.convolve(np.pad(d, 2, "edge"), np.ones(5) / 5, "valid") - level
    out, s, k = [], None, STEP / RATE
    for i, on in enumerate([*(d > -9), False]):
        if on and s is None:
            s = i
        elif not on and s is not None:
            if (i - s) * k >= 0.2:
                out.append((a + s * k, a + i * k, float(d[s:i].max())))
            s = None
    return out


LONG_LETTERS = {"الم", "المص", "الر", "المر", "كهيعص", "طسم", "طس"}    # these take well over two seconds
LETTERS = {"الم", "المص", "الر", "المر", "كهيعص", "طه", "طسم", "طس", "يس", "ص", "حم", "عسق", "ق", "ن"}


def surely(run, words, path, m):
    """When the reading has surely begun: at its first word found in the mushaf.

    A lone word with a long quiet after it is "ameen", written as the first word of the ayah,
    unless the surah opens with separate letters.
    """
    for i, nxt in zip(run[:2], run[1:3]):
        if fold(m.words[path[i]]) in LETTERS:
            break
        if rest(words, nxt) > 3:
            return words[nxt]["s"]
    return words[run[0]]["s"]


def opening(x, level, first, sure, lo, after_fatiha, window=9):
    """Where the reading's sound begins. first: its first word. sure: when it has surely begun."""
    us = utterances(x, lo, sure + 1, level)
    if after_fatiha:               # "ameen", then the imam waits, then the surah
        us = [u for u in us if u[2] > -6]
        waits = [(q[0] - p[1], q[0]) for p, q in zip([(0, lo, 0)] + us, us) if p[1] < lo + window and q[0] - p[1] >= 0.4]
        if waits:
            return max(lo, next((q for w, q in waits if w > 2.5), max(waits)[1]) - LEAD)
    begun = [u for u in us if u[0] <= first + 0.3]
    if begun and first - begun[-1][1] < 0.5:
        first = begun[-1][0]
    return max(lo, first - LEAD)


def after_ameen(x, level, start, most=5.0, words=()):
    """Skip a short sound with a long quiet after it at the very start: "ameen", not the surah.

    most: how long it may last. words: those heard, which allow a shorter quiet where they are no reading.
    """
    us = [u for u in utterances(x, start, start + 20, level) if u[2] > -6]
    for u, nxt in zip(us, us[1:]):
        long, wait = u[1] - us[0][0], nxt[0] - u[1]
        if long > most:
            break
        said = [fold(w["w"]) for w in words if us[0][0] - 0.3 < (w["s"] + w["e"]) / 2 < u[1] + 0.3]
        if wait > 3.2 or wait > 2.8 and long < 2.3 and (not said or said[-1].endswith("مين")):
            return nxt[0] - LEAD
    return start


def begins(x, level, run, words, path, m, lo, start):
    """A later and surer start than the one found after Al-Fatiha, or None.

    The start may lie in the end of Al-Fatiha, or be a long "ameen" where a pause comes before it. The reading
    then begins at a basmala said aloud, or after the last pause that leaves no more words than the ayah has there.
    """
    r = run[0]
    top, letters = words[r]["s"] + 0.5, lambda k: fold(words[k]["w"]) in LETTERS
    if r + 1 < len(words) and (not letters(r) or letters(r + 1)):
        top = max(top, words[r + 1]["s"] + 0.1)       # the first word is often written too early, over the quiet
    us = [u for u in utterances(x, start - 6, top + 1, level) if u[2] > -6]
    pauses = [(q[0] - p[1], q[0]) for p, q in zip([(0, start - 6, 0)] + us, us)]
    most = 5.5 if any(w > 2.5 and abs(at - start) < 1 for w, at in pauses) else 25
    for k in range(lo + 1, min(r + 3, len(words) - 1)):
        if fold(words[k]["w"]) in ("بسم", "اسم", "باسم") and fold(words[k + 1]["w"]) == "الله":
            at = [at for w, at in pauses if w > 0.8 and abs(at - words[k]["s"]) < 1]
            return at[0] - LEAD if at else None
    if sum(m.similarity(words[k]["w"], path[k]) >= 0.7 for k in run[:4]) < 2:
        return None
    s, y, i = m.ref[path[r]]
    room = i - (4 if y == 1 and s != 9 else 0) + 1
    if y == 2:                     # separate letters are an ayah of their own
        room += m.ayah_len[s, 1] - 4 if m.ayah_len[s, 1] <= 6 else 0
    for w, at in reversed(pauses):
        if w > 2.5 and start + 1 < at < top:
            if at - w - start > most:
                return None
            return at - LEAD if sum(words[k]["s"] > at - 0.7 for k in range(lo + 1, r)) <= room else None
    return None


def ending(x, level, last, hi, stop, praying, is_reading):
    """Where the reading's sound ends, leaving out the takbir for ruku.

    The recogniser only knows Quran and writes a takbir as some other word, so it is told by its
    place: a short call after a pause, with the silence of ruku behind it. stop: the next words
    known not to be reading.
    """
    total = len(x) / RATE
    us = [u for u in utterances(x, last - 14, min(hi, last + 9, total), level) if u[2] > -5]
    calls = []                     # utterances, with a word broken by a short dip made whole
    for u in us:
        gap = u[0] - calls[-1][1] if calls else 9
        if gap < 0.3 or gap < 0.9 and u[1] - u[0] <= 0.45:
            calls[-1] = (calls[-1][0], u[1], max(calls[-1][2], u[2]))
        else:
            calls.append(u)
    k = max((i for i, u in enumerate(calls) if u[0] < last), default=None)
    if k is None:
        return min(last + TAIL, hi)
    found = None
    for i in range(k, min(k + 3, len(calls)) if praying else k):
        (s, e, peak), wait = calls[i], calls[i][0] - calls[i - 1][1] if i else 0
        if i > k and wait > 2.7:
            break
        after = calls[i + 1][0] - e if i + 1 < len(calls) else total - e
        # A clearly fainter sound after a likely takbir is only the people behind the imam.
        if wait >= 0.3 and e - s <= 3.5 and after > 1.5 and not is_reading(s, e) \
                and (found is None or peak > calls[found][2] - 5):
            found = i
    if found:
        return min(calls[found - 1][1] + TAIL, calls[found][0] - 0.05)
    while k + 1 < len(calls) and calls[k + 1][0] - calls[k][1] < 1.5 and calls[k + 1][0] < stop - 0.2:
        k += 1
    return min(calls[k][1] + TAIL, max(stop, last))


def sounding(db, a, b):
    """Share of the time that is as loud as the recitation around it."""
    i, j = int(a * RATE / HOP), int(b * RATE / HOP)
    return float((db[i:j] > np.percentile(db, 80) - 14).mean()) if j > i else 0.0


# ---------- whole job ----------

def analyse(path, progress=lambda stage, f: None, words=None):
    """words: what an earlier run already heard, to skip the slow listening."""
    m, _ = tools()
    progress("بفتح التسجيل", 0)
    x = engine.decode(path)
    if len(x) < RATE:
        raise ValueError("الملف مفيهوش صوت مقروء")
    db = loudness(x)
    if words is None:
        words, where = listen(x, db, lambda f: progress("بسمع التلاوة", f))
    else:
        where = align(m, [w["w"] for w in words])
    mark_rests(words, db)
    for i, w in enumerate(words):
        if w.pop("kin", False):    # placed by an earlier run
            where[i] = -1
    where = settle(words, where, m)
    runs = add_short(add_kin(add_lost(find_runs(words, where, m), words, where, m), words, where, m), words, where, m)
    is_fatiha = [bool(m.surah[where[r[0]]] == 1) for r in runs]
    praying = any(is_fatiha) or lone_calls(words) >= 2
    sections = []
    for n, r in enumerate(runs):
        progress("بحدد أماكن القص", n / len(runs))
        lo = runs[n - 1][-1] if n else -1
        hi = runs[n + 1][0] if n + 1 < len(runs) else len(words)
        between = range(lo + 1, r[0])
        follows = bool(n and is_fatiha[n - 1] and not is_fatiha[n]) \
            and not any(is_ritual(words, k) for k in between if fold(words[k]["w"]) != "امين")
        a, b = widen(r, words, where, m, lo, hi, follows, any(is_fatiha[:n]) or praying and len(r) >= 60)
        level = np.median(db[int(words[a]["s"] * RATE / HOP):int(words[b]["e"] * RATE / HOP) + 1])
        floor = max([sections[-1]["end"] if sections and not is_fatiha[n - 1] else 0.0]
                    + ([words[lo]["e"]] if n else []) + [words[k]["e"] for k in between if k < a and is_ritual(words, k)])
        if follows:
            floor = max(floor, words[lo].get("over", 0.0))
        sure = surely(r, words, where, m) if follows else words[r[0]]["s"]
        start = opening(x, level, words[a]["s"], sure, floor, follows, 15 if follows and words[lo].get("over") and not words[lo]["tail"] else 9)

        def is_reading(s, e):
            mid = [k for k in r if s - 0.2 <= (words[k]["s"] + words[k]["e"]) / 2 <= e + 0.2]
            return any(fold(words[k]["w"]) != "الله" and m.similarity(words[k]["w"], where[k]) >= 0.7 for k in mid)

        limit = words[hi]["s"] if hi < len(words) else len(x) / RATE
        stop = next((words[k]["s"] for k in range(b + 1, hi) if is_ritual(words, k)), limit)
        end = ending(x, level, words[b]["e"], max(limit, words[b]["e"]), stop, praying and not is_fatiha[n], is_reading)
        if follows:
            s, y, _ = m.ref[where[r[0]]]
            opens = {fold(m.words[k]) for k in np.flatnonzero(m.surah == s)[:5]} & LETTERS if y <= 2 else set()
            sure = begins(x, level, r, words, where, m, lo, start)
            if sure:
                start = sure
            elif not opens or opens & LONG_LETTERS:
                start = min(after_ameen(x, level, start, 2.5 if opens else 5.0, words[lo + 1:r[-1] + 1]), max(start, end - 1))
        if end - start < 1:
            continue
        if sections and sections[-1]["end"] > start:
            if sections[-1]["fatiha"]:
                sections[-1]["end"] = round(start, 2)
            else:
                start = sections[-1]["end"]
        ps = [where[i] for i in r]
        many = Counter(int(m.surah[p]) for p in ps)            # a few stray words do not name another surah
        ps = [p for p in ps if many[int(m.surah[p])] >= min(6, len(ps) // 3)]
        # The same reading goes on, over sound the model wrote nothing for.
        joined = bool(sections and 0 <= ps[0] - where[runs[n - 1][-1]] < 60 and 0 < start - sections[-1]["end"] < 40
                      and not any(is_ritual(words, k) for k in between)
                      and sounding(db, sections[-1]["end"], start) > 0.4)
        # After Al-Fatiha nothing but reading comes before the takbir, so unmatched words join it up.
        if n and any(is_fatiha[:n]) and not is_fatiha[n] and not is_fatiha[n - 1] and not any(is_ritual(words, k) for k in between):
            joined = joined or all(rest(words, k) < LONG_PAUSE for k in range(lo + 1, r[0] + 1))
        # In a prayer, a short piece on its own is the tasleem or tashahhud, which share words with the Quran.
        goes_on = joined or n and (is_fatiha[n - 1] or 0 <= ps[0] - where[runs[n - 1][-1]] < 300)
        if praying and not is_fatiha[n] and not goes_on and end - start < 25:
            continue
        sims = [m.similarity(words[i]["w"], where[i]) for i in r if not words[i].get("kin")] or [0.0]
        sections.append({"id": n, "start": round(start, 2), "end": round(end, 2),
                         "from": m.ref[ps[0]][:2], "to": m.ref[ps[-1]][:2], "fatiha": is_fatiha[n], "joined": joined, "unsure": bool(words[r[0]].get("unsure")),
                         "clear": round(float(np.mean(sims)), 2)})
    sections = join(sections)
    step = max(1, len(db) // 1500)
    wave = [round(float(v), 1) for v in db[:len(db) // step * step].reshape(-1, step).max(1)]
    return {"file": str(path), "duration": len(x) / RATE, "sections": sections, "wave": wave, "words": [
        {**w, "s": round(w["s"], 2), "e": round(w["e"], 2), "p": round(w["p"], 2), "q": int(q)}
        for w, q in zip(words, where)]}


def join(sections):
    """Sections that touch and are not split by Al-Fatiha are one reading."""
    out = []
    for s in sections:
        p = out[-1] if out else None
        if p and (s["start"] - p["end"] < 0.3 or s.pop("joined", False)) and not s["fatiha"] and not p["fatiha"]:
            w0, w1 = p["end"] - p["start"], s["end"] - s["start"]
            p["clear"] = round((p["clear"] * w0 + s["clear"] * w1) / (w0 + w1), 2)
            p["end"], p["to"] = s["end"], s["to"]
        else:
            out.append(s)
    return out


def export(src, sections, target, fade_in=0.05, fade_out=0.25, preview=False, fx=None, progress=lambda f: None):
    """Write the chosen sections back to back as one MP3, at the recording's own rate and channels.

    fx: sound improvements chosen by the user, from effects.settings.
    """
    info = engine.probe(src)
    rate = info["rate"] if info["rate"] in (32000, 44100, 48000) else 44100
    stereo = info["channels"] >= 2 and not preview
    layout = "stereo" if stereo else "mono"
    spans = [(int(s["start"] * rate), int(s["end"] * rate)) for s in sections]
    fi, fo = int(fade_in * rate), int(fade_out * rate)
    tmp = Path(str(target) + ".part")
    chain = effects.Chain(fx, rate, 2 if stereo else 1, sum(e - s for s, e in spans) / rate) if fx else None
    with av.open(str(src)) as c, av.open(str(tmp), "w", format="mp3") as o:
        ost = o.add_stream("libmp3lame", rate=rate)
        ost.codec_context.layout = layout
        ost.codec_context.bit_rate = 64000 if preview else 128000 if info["bitrate"] < 100000 or not stereo else 192000
        fifo, sent = av.AudioFifo(), [0]

        def improve(a):
            for b in chain.push(a / np.float32(32768)) if a is not None else chain.flush():
                write((np.clip(b, -1, 1) * 32767).astype(np.int16))

        def write(a):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(a), format="s16p", layout=layout)
            f.sample_rate, f.pts, f.time_base = rate, sent[0], Fraction(1, rate)
            sent[0] += a.shape[1]
            fifo.write(f)
            while (g := fifo.read(1152)) is not None:
                o.mux(ost.encode(g))

        res = av.AudioResampler(format="s16p", layout=layout, rate=rate)
        pos, k = 0, 0

        def take(a):
            nonlocal pos, k
            n = a.shape[1]
            while k < len(spans) and spans[k][0] < pos + n:
                s, e = spans[k]
                i, j = max(s, pos), min(e, pos + n)
                if j > i:
                    part = a[:, i - pos:j - pos].astype(np.float32)
                    t = np.arange(i, j)
                    gain = np.interp(t, [s, s + fi, e - fo, e], [0, 1, 1, 0]).astype(np.float32)
                    (improve if chain else write)((part * gain).astype(np.int16))
                if e > pos + n:
                    break
                k += 1
            pos += n

        s = c.streams.audio[0]
        for packet in c.demux(s):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue
            for f in frames:
                f.pts = None
                for r in res.resample(f):
                    take(r.to_ndarray())
            if k >= len(spans):
                break
            progress(min(1.0, pos / spans[-1][1]))
        for r in res.resample(None):
            take(r.to_ndarray())
        if chain:
            improve(None)
        if (g := fifo.read(0, partial=True)) is not None:
            o.mux(ost.encode(g))
        o.mux(ost.encode(None))
    tmp.replace(target)
    return sent[0] / rate


def title(sec):
    (s, a), (s2, b) = sec["from"], sec["to"]
    if s == s2 == 1:
        return "الفاتحة"
    if sec.get("unsure"):
        return "سورة قصيرة" if sec["end"] - sec["start"] < 120 else "قراءة، السورة مش متحددة"
    if s == s2:
        return f"{SURAHS[s-1]} {a}" + (f"–{b}" if a != b else "")
    return f"{SURAHS[s-1]} {a} – {SURAHS[s2-1]} {b}"


NUMBERED = re.compile(r"(voice|rec|record|recording|audio|aud|sound|track|تسجيل|تسجيل صوتي|صوت|ملف)?[\s\d()_.\-]*", re.I)


def surah_name(data, m):
    """What to call a file whose own name is only a number: its surahs, or None where they are not sure.

    Told by the words really read, not by the two ends of a part: a few stray words can match any surah."""
    keep = [s for s in data["sections"] if s["keep"]]
    # Badly heard words that go along the ayat letter by letter name their surah as surely as clear ones.
    along = lambda s: sum(bool(w.get("kin")) and s["start"] <= w["s"] < s["end"] for w in data["words"])
    sure = [s for s in keep if not s.get("unsure") and (s["clear"] >= 0.6 or along(s) >= 20)]
    long = lambda ss: sum(s["end"] - s["start"] for s in ss)
    if not sure or long(sure) < 0.5 * long(keep):
        return None
    read = [w["q"] for w in data["words"] if w.get("q", -1) >= 0 and any(s["start"] - 0.2 <= w["s"] < s["end"] for s in sure)]
    count = Counter(int(m.surah[q]) for q in read if m.surah[q] != 1)
    if not count:
        return None
    total, size = sum(count.values()), {k: int((m.surah == k).sum()) for k in count}
    most = max(count.values()) >= 0.5 * total
    ks = [k for k, n in count.items() if n >= max(5, 0.1 * total) or not most and n >= 0.6 * size[k]]
    if not ks:
        return None
    if len(ks) == 1 and most:
        s, end = ks[0], max(y for k, y in m.ayah_len if k == ks[0])
        ayat = Counter(m.ref[q][1] for q in read if m.surah[q] == s)
        real = [y for y, n in ayat.items() if n >= min(3, m.ayah_len[s, y])] or list(ayat)
        blocks = []
        for y in sorted(real):         # a few words like those of a far ayah are not that ayah
            if not blocks or y - blocks[-1][-1] > 10:
                blocks.append([])
            blocks[-1].append(y)
        said = lambda b: sum(ayat[y] for y in b)
        blocks = [b for b in blocks if said(b) >= 0.1 * said(real)]
        lo, hi = blocks[0][0], blocks[-1][-1]
        where = "" if lo <= 2 and hi >= end - 1 else f" آية {lo}" if lo == hi else f" من {lo} إلى {hi}"
        return SURAHS[s - 1] + where
    if len(ks) > 3 and max(ks) - min(ks) < len(ks) + 2:
        return f"من {SURAHS[min(ks) - 1]} إلى {SURAHS[max(ks) - 1]}"
    if len(ks) == 1:                   # a talk quoting from many places
        ks = [k for k, n in count.items() if n >= 5]
    top = sorted(ks, key=count.get)[-3:]
    return " و".join(SURAHS[k - 1] for k in ks if k in top) + (" وغيرها" if len(ks) > 3 else "")


def safe_name(t):
    return re.sub(r'[\\/:*?"<>|]', "-", t)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    r = analyse(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(r, ensure_ascii=False), "utf-8")
