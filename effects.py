"""Sound improvements the user may put on one recording: noise, tone, level, echo, speed. All off by default."""
import io
import wave
from fractions import Fraction

import av
import numpy as np

# name: (lowest, highest, off)
KNOBS = {"noise": (0, 100, 0), "hum": (0, 1, 0), "sharp": (0, 100, 0), "clear": (0, 100, 0), "bass": (-10, 10, 0),
         "treble": (-10, 10, 0), "even": (0, 100, 0), "volume": (-20, 20, 0), "echo": (0, 100, 0), "room": (0, 100, 40),
         "speed": (70, 130, 100), "pitch": (-4, 4, 0), "fade_in": (0, 10, 0), "fade_out": (0, 10, 0)}


def settings(given):
    """Every knob inside its limits. What is missing or senseless is off."""
    out = {}
    for k, (lo, hi, off) in KNOBS.items():
        try:
            v = float(given.get(k, off))
        except (TypeError, ValueError):
            v = off
        out[k] = min(hi, max(lo, v)) if v == v else off
    return out


def idle(fx):
    return all(fx[k] == off for k, (_, _, off) in KNOBS.items() if k != "room")


class Graph:
    """A chain of ffmpeg filters fed with arrays of shape (channels, samples), float."""

    def __init__(self, filters, rate, channels):
        self.rate, self.layout, self.sent = rate, "stereo" if channels == 2 else "mono", 0
        g = self.g = av.filter.Graph()
        last = g.add_abuffer(sample_rate=rate, format="fltp", layout=self.layout, time_base=Fraction(1, rate))
        for name, args in [*filters, ("aformat", f"sample_fmts=fltp:sample_rates={rate}:channel_layouts={self.layout}")]:
            node = g.add(name, args)
            last.link_to(node)
            last = node
        last.link_to(g.add("abuffersink"))
        g.configure()

    def pull(self):
        out = []
        while True:
            try:
                out.append(self.g.pull().to_ndarray())
            except (av.error.BlockingIOError, av.error.EOFError):
                return out

    def push(self, a):
        f = av.AudioFrame.from_ndarray(np.ascontiguousarray(a, np.float32), format="fltp", layout=self.layout)
        f.sample_rate, f.pts, f.time_base = self.rate, self.sent, Fraction(1, self.rate)
        self.sent += a.shape[1]
        self.g.push(f)
        return self.pull()

    def flush(self):
        self.g.push(None)
        return self.pull()


class Quieter:
    """Takes away the steady noise of the place: fans, hiss, traffic.

    The noise is what stays in every pitch even in the quietest moments of the last ten seconds, so it is learned
    from the recording itself and followed when it changes.
    """
    SPAN, FIRST = 10, 6            # seconds the noise is learned over, and heard before anything comes out

    def __init__(self, amount, rate, channels):
        self.n = n = 1 << round(np.log2(rate * 0.043))
        self.hop, self.rate = n // 4, rate
        self.win = np.sqrt(np.hanning(n + 1)[:-1]).astype(np.float32)
        self.least = 10 ** (-0.3 * amount / 20)            # how far noise is turned down: up to 30 dB
        self.over = 1 + amount / 100
        self.block = int(rate / self.hop)                  # frames in about a second
        self.lows, self.smooth, self.snr = [], None, None
        self.waiting = np.zeros((channels, n - self.hop), np.float32)
        self.tail = np.zeros((channels, n - self.hop), np.float32)
        self.skip, self.took, self.gave = n - self.hop, 0, 0

    def _learn(self, power):
        """Lowest smoothed power of each pitch, second by second."""
        if self.smooth is None and len(power):
            self.smooth = power[:20].mean(0)
        for i in range(0, len(power), self.block):
            low = None
            for p in power[i:i + self.block]:
                self.smooth = 0.9 * self.smooth + 0.1 * p
                low = self.smooth if low is None else np.minimum(low, self.smooth)
            self.lows.append(low)
        self.lows = self.lows[-self.SPAN:]

    def _work(self, last=False):
        n, hop, x = self.n, self.hop, self.waiting
        frames = (x.shape[1] - n) // hop + 1
        frames -= 0 if last else frames % self.block
        if frames < 1:
            return []
        s = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n, 1)[:, :frames * hop:hop] * self.win)
        power = (np.abs(s) ** 2).mean(0) + 1e-12
        real = power[0 if self.lows else 3:len(power) - 12 if last else None]     # not the silence put at both ends
        self._learn(real if len(real) or self.lows else power)
        noise = np.min(self.lows, 0) * 3.2 * self.over     # the lowest moment lies below the usual noise
        gain = np.empty(power.shape, np.float32)
        for i, p in enumerate(power):
            now = p / noise
            likely = np.maximum(now - 1, 0)
            snr = likely if self.snr is None else 0.96 * self.snr + 0.04 * likely
            snr = np.maximum(snr, 0.1 * likely)           # let the start of a letter through
            g = snr / (1 + snr)
            self.snr = g * g * now
            gain[i] = g
        k = np.array([0.25, 0.5, 0.25])
        gain[:, 1:-1] = k[0] * gain[:, :-2] + k[1] * gain[:, 1:-1] + k[2] * gain[:, 2:]
        y = np.fft.irfft(s * np.maximum(gain, self.least), n) * self.win / 2
        out = np.zeros((x.shape[0], (frames - 1) * hop + n), np.float32)
        out[:, :self.tail.shape[1]] = self.tail
        for i in range(frames):
            out[:, i * hop:i * hop + n] += y[:, i]
        self.waiting, self.tail = x[:, frames * hop:], out[:, frames * hop:]
        out = out[:, :frames * hop]
        a = min(self.skip, out.shape[1])
        self.skip -= a
        return [out[:, a:]]

    def push(self, a):
        self.took += a.shape[1]
        self.waiting = np.concatenate([self.waiting, a], 1)
        if self.waiting.shape[1] < (3 if self.lows else self.FIRST) * self.rate:
            return []
        out = self._work()
        self.gave += sum(b.shape[1] for b in out)
        return out

    def flush(self):
        end = self.took - self.gave
        self.waiting = np.pad(self.waiting, ((0, 0), (0, 2 * self.n)))
        out = np.concatenate([np.zeros((self.waiting.shape[0], 0), np.float32), *self._work(True)], 1)
        return [out[:, :end]]


class Hall:
    """Echo of a large room: the sound spread over a dying tail."""

    def __init__(self, amount, room, rate, channels):
        length = 0.7 + 2.3 * room / 100                    # seconds until it has died away
        n, rnd = int(length * rate), np.random.default_rng(7)
        t = np.arange(n) / rate
        dark = np.exp(-np.arange(24) / 5.0)
        tail = np.stack([np.convolve(rnd.standard_normal(n), dark / dark.sum(), "same") for _ in range(channels)])
        tail *= np.exp(-6.9 * t / length)
        tail = np.pad(tail, ((0, 0), (int(0.025 * rate), 0)))
        self.wet = tail / np.sqrt((tail ** 2).sum(1, keepdims=True)) * 0.7 * (amount / 100) ** 1.3
        self.size = 1 << int(np.ceil(np.log2(tail.shape[1] * 2)))
        self.step = self.size - tail.shape[1]
        self.spectrum = np.fft.rfft(self.wet, self.size)
        self.waiting, self.over = np.zeros((channels, 0), np.float32), np.zeros((channels, tail.shape[1]))

    def _block(self, a):
        y = np.fft.irfft(np.fft.rfft(a, self.size) * self.spectrum, self.size)
        y[:, :self.over.shape[1]] += self.over
        y[:, :a.shape[1]] += a
        self.over = y[:, a.shape[1]:a.shape[1] + self.over.shape[1]].copy()
        return y[:, :a.shape[1]]

    def push(self, a):
        self.waiting, out = np.concatenate([self.waiting, a], 1), []
        while self.waiting.shape[1] >= self.step:
            out.append(self._block(self.waiting[:, :self.step]))
            self.waiting = self.waiting[:, self.step:]
        return out

    def flush(self):
        last = [self._block(self.waiting)] if self.waiting.shape[1] else []
        return [*last, self.over]


class Chain:
    """All the chosen improvements in a fixed order. seconds: length of what goes in, for the closing fade."""

    def __init__(self, fx, rate, channels, seconds=None):
        first, last, turn = [], [], 2 ** (fx["pitch"] / 12)
        if fx["hum"]:
            first += [("highpass", "f=75"), *[("bandreject", f"f={f}:width_type=q:w=12") for f in (50, 100, 150)]]
        if fx["sharp"]:
            first += [("deesser", f"i={fx['sharp'] / 100:.2f}:m=0.6:f=0.5")]
        if fx["bass"]:
            first += [("bass", f"g={fx['bass']}:f=160")]
        if fx["clear"]:            # less of the boom, more of what makes letters distinct
            first += [("equalizer", f"f=320:width_type=o:w=1.4:g={-0.04 * fx['clear']:.2f}"),
                      ("equalizer", f"f=3000:width_type=o:w=1.6:g={0.07 * fx['clear']:.2f}")]
        if fx["treble"]:
            first += [("treble", f"g={fx['treble']}:f=5000")]
        if fx["even"]:
            first += [("dynaudnorm", f"f=300:g=15:p=0.8:m={1 + 0.07 * fx['even']:.2f}")]
        if fx["pitch"]:
            first += [("asetrate", str(round(rate * turn))), ("aresample", str(rate))]
        if fx["pitch"] or fx["speed"] != 100:
            first += [("atempo", f"{fx['speed'] / 100 / turn:.5f}")]
        if fx["volume"]:
            last += [("volume", f"{fx['volume']}dB")]
        if seconds and fx["fade_in"]:
            last += [("afade", f"t=in:st=0:d={fx['fade_in']}")]
        if seconds and fx["fade_out"]:
            end = seconds * 100 / fx["speed"]
            last += [("afade", f"t=out:st={max(0, end - fx['fade_out']):.2f}:d={min(end, fx['fade_out'])}")]
        last += [("alimiter", "limit=0.95:level=0")]       # louder never means distorted
        self.parts = [Quieter(fx["noise"], rate, channels)] if fx["noise"] else []
        if first:
            self.parts.append(Graph(first, rate, channels))
        if fx["echo"]:
            self.parts.append(Hall(fx["echo"], fx["room"], rate, channels))
        self.parts.append(Graph(last, rate, channels))

    def _through(self, arrays, k):
        for p in self.parts[k:]:
            arrays = [b for a in arrays if a.shape[1] for b in p.push(a)]
        return arrays

    def push(self, a):
        return self._through([a], 0)

    def flush(self):
        out = []
        for k, p in enumerate(self.parts):
            out += self._through(p.flush(), k + 1)
        return out


LEAD = 6.0                         # seconds heard before the sample, for the noise filter to settle


def sample(path, start, length, fx):
    """A few seconds of the recording with the improvements on, as WAV."""
    begin = max(0.0, start - LEAD)
    with av.open(str(path)) as c:
        s = c.streams.audio[0]
        rate, channels = s.codec_context.sample_rate, min(2, s.codec_context.channels)
        res = av.AudioResampler(format="fltp", layout="stereo" if channels == 2 else "mono", rate=rate)
        if begin > 1:
            c.seek(int((begin - 0.5) * av.time_base))
        got, at, want = [], None, int((start - begin + length) * rate)
        for packet in c.demux(s):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue
            for f in frames:
                at = (f.time or 0.0) if at is None else at
                f.pts = None
                got += [r.to_ndarray() for r in res.resample(f)]
            if at is not None and sum(a.shape[1] for a in got) >= want + max(0, begin - at) * rate:
                break
    if not got:
        raise ValueError("مفيش صوت عند المؤشر")
    x = np.concatenate(got, 1)[:, int(max(0, begin - at) * rate):][:, :want]
    chain = Chain(fx, rate, channels)
    y = np.concatenate([b for i in range(0, x.shape[1], 8192) for b in chain.push(x[:, i:i + 8192])] + chain.flush(), 1)
    a = int((start - begin) * 100 / fx["speed"] * rate)
    y = y[:, a:a + int(length * 100 / fx["speed"] * rate)]
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.clip(y, -1, 1).T * 32767).astype("<i2").tobytes())
    return out.getvalue()
