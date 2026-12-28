"""Match a stream of recognised words to the whole mushaf.

A Viterbi pass over every word position in the Quran plus one "not Quran" state.
It follows the reciter through normal reading, repeats, skips and jumps, and leaves
takbir, tasbih, tashahhud and talk in the "not Quran" state.
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
_MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                       "ؤ": "و", "ئ": "ي", "ء": None})

SURAHS = ("الفاتحة البقرة آل_عمران النساء المائدة الأنعام الأعراف الأنفال التوبة يونس هود يوسف الرعد إبراهيم "
          "الحجر النحل الإسراء الكهف مريم طه الأنبياء الحج المؤمنون النور الفرقان الشعراء النمل القصص العنكبوت "
          "الروم لقمان السجدة الأحزاب سبأ فاطر يس الصافات ص الزمر غافر فصلت الشورى الزخرف الدخان الجاثية الأحقاف "
          "محمد الفتح الحجرات ق الذاريات الطور النجم القمر الرحمن الواقعة الحديد المجادلة الحشر الممتحنة الصف "
          "الجمعة المنافقون التغابن الطلاق التحريم الملك القلم الحاقة المعارج نوح الجن المزمل المدثر القيامة "
          "الإنسان المرسلات النبأ النازعات عبس التكوير الانفطار المطففين الانشقاق البروج الطارق الأعلى الغاشية "
          "الفجر البلد الشمس الليل الضحى الشرح التين العلق القدر البينة الزلزلة العاديات القارعة التكاثر العصر "
          "الهمزة الفيل قريش الماعون الكوثر الكافرون النصر المسد الإخلاص الفلق الناس").replace("_", "\u00a0").split(" ")

STEP = np.array([0.7, 0.0, 0.7, 1.3, 1.8, 2.2, 2.5, 2.8, 3.0, 3.2], np.float32)  # advance by 0..9 words
BACK, BACK_COST, JUMP_COST, SWITCH = 200, 2.6, 6.0, 1.8
C_BACK, C_JUMP, C_ENTER = 10, 254, 255


def fold(w):
    return re.sub(r"[^\u0621-\u064a]", "", _MARKS.sub("", w).translate(_FOLD))


class Mushaf:
    def __init__(self):
        assert len(SURAHS) == 114
        self.words, self.ref = [], []          # plain word, (surah, ayah, index in ayah)
        self.ayah_len = {}
        for line in (DATA / "quran-simple-clean.txt").read_text("utf-8-sig").splitlines():
            p = line.split("|")
            if len(p) != 3:
                continue
            s, a, ws = int(p[0]), int(p[1]), p[2].split()
            self.ayah_len[s, a] = len(ws)
            for i, w in enumerate(ws):
                self.words.append(w)
                self.ref.append((s, a, i))
        folded = [fold(w) or w for w in self.words]
        uniq = sorted(set(folded))
        at = {w: i for i, w in enumerate(uniq)}
        self.uid = np.array([at[w] for w in folded])
        self.uniq = uniq
        self.ulen = np.array([len(w) for w in uniq])
        self.codes = np.zeros((len(uniq), self.ulen.max()), np.int32)
        for i, w in enumerate(uniq):
            self.codes[i, :len(w)] = [ord(c) for c in w]
        self.surah = np.array([r[0] for r in self.ref])
        self.upto = np.concatenate([[0], np.cumsum([len(w) for w in folded])])      # letters before each word
        self.letters = np.array([ord(c) for w in folded for c in w], np.int16)
        self._sim = lru_cache(maxsize=3000)(self._similarity)      # about 60 KB a word

    def _similarity(self, w):
        """Edit similarity of one word to every distinct Quran word."""
        n, width = self.codes.shape
        prev = np.tile(np.arange(width + 1, dtype=np.int16), (n, 1))
        for i, ch in enumerate(w, 1):
            cur = np.empty_like(prev)
            cur[:, 0] = i
            sub = prev[:, :-1] + (self.codes != ord(ch))
            up = np.minimum(sub, prev[:, 1:] + 1)
            for j in range(width):
                cur[:, j + 1] = np.minimum(up[:, j], cur[:, j] + 1)
            prev = cur
        d = prev[np.arange(n), self.ulen]
        return (1 - d / np.maximum(self.ulen, len(w))).astype(np.float32)

    def similarity(self, heard, pos):
        f = fold(heard)
        return float(self._sim(f)[self.uid[pos]]) if f else 0.0

    def emission(self, heard):
        f = fold(heard)
        if not f:
            return None
        s, w = self._sim(f), 2.2 * min(len(f), 5) / 4
        return ((s - 0.55) * w)[self.uid]


    def seek(self, said, lo=0, hi=None):
        """Where between two words of the text a string of letters fits best, counted as in pipeline.go_on:
        (score, best score elsewhere, last letter that fits, the word of the text it ends in)."""
        text = self.letters[self.upto[lo]:self.upto[len(self.words) if hi is None else hi]]
        at = np.arange(len(text) + 1) * 0.7
        row, top, best = np.zeros(len(at)), np.zeros(len(at)), (0.0, 0, 0)
        for k, c in enumerate(said):
            v = np.zeros(len(at))
            np.maximum(row[:-1] + np.where(text == c, 1.0, -0.8), row[1:] - 0.7, out=v[1:])
            np.maximum(v, 0, out=v)
            v += at
            np.maximum.accumulate(v, out=v)
            v -= at
            row = v
            np.maximum(top, row, out=top)
            j = int(row.argmax())
            if row[j] > best[0]:
                best = float(row[j]), k, j
        score, k, j = best
        top[max(0, j - 400):j + 400] = 0
        return score, float(top.max()), k, int(np.searchsorted(self.upto, self.upto[lo] + j)) - 1


def _advance(score, garbage):
    """Best predecessor of each position. Returns values and a one-byte code."""
    n = len(score)
    best = score - STEP[0]
    code = np.zeros(n, np.uint8)
    for k in range(1, len(STEP)):
        v = score[:-k] - STEP[k]
        m = v > best[k:]
        best[k:][m] = v[m]
        code[k:][m] = k
    # Going back up to BACK words to repeat: sliding maximum with its offset, by doubling.
    pad = np.full(BACK + 1, -1e9, np.float32)
    val = np.concatenate([score[1:], pad])
    off = np.ones(len(val), np.int16)
    span = 1
    while span < BACK:
        step = min(span, BACK - span)
        other, ooff = val[step:], off[step:] + step
        m = other > val[:-step]
        val, off = val.copy(), off.copy()
        val[:-step][m] = other[m]
        off[:-step][m] = ooff[m]
        span += step
    v = val[:n] - BACK_COST
    m = v > best
    best[m] = v[m]
    code[m] = (C_BACK - 1 + off[:n][m]).astype(np.uint8)
    top = int(score.argmax())
    m = best < score[top] - JUMP_COST
    best[m] = score[top] - JUMP_COST
    code[m] = C_JUMP
    m = best < garbage - SWITCH
    best[m] = garbage - SWITCH
    code[m] = C_ENTER
    return best, code, top


def align(mushaf, heard, block=1200, ahead=150):
    """heard: list of words. Returns one mushaf position per word, or -1 for not Quran."""
    path, n = [], len(mushaf.words)
    score = np.full(n, -1e6, np.float32)
    garbage = 0.0
    i = 0
    while i < len(heard):
        end = min(len(heard), i + block + ahead)
        codes, tops, gfrom, saved = [], [], [], None
        stop = end if end == len(heard) else i + block
        for t in range(i, end):
            e = mushaf.emission(heard[t])
            best, code, top = _advance(score, garbage)
            leave = float(score[top]) - SWITCH
            gfrom.append(top if leave > garbage else -1)
            garbage = max(garbage, leave)
            score = best + (e if e is not None else 0)
            codes.append(code)
            tops.append(top)
            if t == stop - 1:
                saved = (score.copy(), garbage)
        state = int(score.argmax()) if score.max() > garbage else -1
        part = []
        for t in range(end - i - 1, -1, -1):
            part.append(state)
            if state == -1:
                state = gfrom[t]
            else:
                c = int(codes[t][state])
                if c == C_ENTER:
                    state = -1
                elif c == C_JUMP:
                    state = tops[t]
                elif c >= C_BACK:
                    state += c - C_BACK + 1
                else:
                    state -= c
        part.reverse()
        path += part[:stop - i]
        if stop < len(heard):
            # Pin the committed state so the next block continues the same path.
            score, garbage = saved
            last = path[-1]
            base = garbage if last == -1 else float(score[last])
            score = np.full(n, -1e6, np.float32)
            garbage = 0.0 if last == -1 else -1e6
            if last != -1:
                score[last] = 0.0
        i = stop
    return tidy(mushaf, heard, path)


def tidy(mushaf, heard, path):
    """Undo matches that hang on nothing: short trips to a far place, and weak ends."""
    path = list(path)
    pieces, cur = [], []
    for i, p in enumerate(path):
        if p < 0:
            continue
        if cur and not -BACK <= p - path[cur[-1]] <= 60:
            pieces.append(cur)
            cur = []
        cur.append(i)
    if cur:
        pieces.append(cur)
    for k, c in enumerate(pieces):
        near = lambda a, b: -BACK <= path[b] - path[a] <= 120
        if len({path[i] for i in c}) < 8 and 0 < k < len(pieces) - 1 and near(pieces[k - 1][0], pieces[k + 1][-1]):
            for i in c:
                path[i] = -1
            continue
        for side in (c, c[::-1]):
            for i in side:
                if mushaf.similarity(heard[i], path[i]) >= 0.5:
                    break
                path[i] = -1
    return path
