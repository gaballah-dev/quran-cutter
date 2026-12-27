"""Audio decoding, voice detection and recitation recognition. Runs fully offline."""
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import av
import numpy as np

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "model"
RATE = 16000


def probe(path):
    with av.open(str(path)) as c:
        s = c.streams.audio[0]
        dur = c.duration / av.time_base if c.duration else 0.0
        return {"duration": dur, "bitrate": c.bit_rate or 0, "codec": s.codec_context.name,
                "rate": s.codec_context.sample_rate, "channels": s.codec_context.channels}


def steady_mp3(path):
    """True for constant bit rate, where the browser's clock agrees with ours."""
    i = probe(path)
    rate = path.stat().st_size * 8 / max(1, i["duration"]) / 1000
    return i["codec"].startswith("mp3") and any(abs(rate - r) < r * 0.01 for r in
                                                (64, 80, 96, 112, 128, 160, 192, 224, 256, 320))


def decode(path, start=0.0, length=None, rate=RATE):
    """Decode to mono float32. Damaged packets are skipped, not fatal."""
    out, got = [], 0
    want = None if length is None else int(length * rate)
    with av.open(str(path)) as c:
        s = c.streams.audio[0]
        res = av.AudioResampler(format="s16", layout="mono", rate=rate)
        skip = int(start * rate)
        for packet in c.demux(s):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue
            for f in frames:
                f.pts = None
                for r in res.resample(f):
                    a = r.to_ndarray().reshape(-1)
                    if skip:
                        cut = min(skip, len(a))
                        a, skip = a[cut:], skip - cut
                    if len(a):
                        out.append(a)
                        got += len(a)
            if want is not None and got >= want:
                break
        for r in res.resample(None):
            a = r.to_ndarray().reshape(-1)[skip:]
            if len(a):
                out.append(a)
    if not out:
        return np.zeros(0, np.float32)
    x = np.concatenate(out)
    if want is not None:
        x = x[:want]
    return x.astype(np.float32) / 32768.0


def _ensure_tokenizer():
    """Build tokenizer.json from the model's own vocabulary, so nothing is fetched online."""
    target = MODEL_DIR / "tokenizer.json"
    if target.exists():
        return
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    vocab = json.loads((MODEL_DIR / "vocabulary.json").read_text("utf-8"))
    special = [t for t in vocab if t.startswith("<|") and t.endswith("|>")]
    tok = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(vocab)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    stamps = [t for t in special if t[2:-2].replace(".", "").isdigit()]
    tok.add_special_tokens([AddedToken(t, special=True) for t in special if t not in stamps])
    tok.add_tokens([AddedToken(t, special=False) for t in stamps])
    tok.save(str(target))


def load_model():
    """Two jobs at a time on two threads each: fills a 4-core laptop without choking it."""
    from faster_whisper import WhisperModel
    _ensure_tokenizer()
    return WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8", cpu_threads=2, num_workers=2)


MAX_TOKENS = 440        # vocalised Arabic is token-heavy: 27 s of fast reading passes 224


def recognise(model, clips, no_loops=False):
    """Words of several clips (each under 30 s) at once: [[{w, s, e, p}]], times within the clip."""
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    tok = Tokenizer(model.hf_tokenizer, True, task="transcribe", language="ar")
    enc = model.encode(np.stack([pad_or_trim(model.feature_extractor(c)) for c in clips]))
    prompt = [*tok.sot_sequence, tok.no_timestamps]
    res = model.model.generate(enc, [prompt] * len(clips), beam_size=2, max_length=MAX_TOKENS,
                               no_repeat_ngram_size=5 if no_loops else 0)
    text = [[t for t in r.sequences_ids[0] if t < tok.eot] for r in res]
    found = model.find_alignment(tok, text, enc, [max(1, len(c) // 160) for c in clips])
    return [[{"w": w["word"].strip(), "s": float(w["start"]), "e": float(w["end"]), "p": float(w["probability"])}
             for w in ws if w["word"].strip()] for ws in found]
