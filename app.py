"""Local web screen for the cutter. Listens on this computer only.

app.py [files...] [--folder PATH] [--no-browser]
"""
import ctypes
import hashlib
import html
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlparse

import effects
import engine
import pipeline

ROOT = Path(__file__).parent
WORK, OUT = ROOT / "work", ROOT / "output"
QUEUE = WORK / "queue.json"
RESULTS = "القراءة بعد القص"          # made inside a chosen folder; never scanned as input
SUMMARY = "ملخص النتايج.html"
BETTER = " (محسّن)"                 # added to the name of a file with sound improvements
KINDS = {".mp3", ".m4a", ".wav", ".3gpp", ".3gp", ".amr", ".aac", ".ogg", ".opus", ".flac", ".wma", ".mp4"}
PORT = 8777
URL = f"http://127.0.0.1:{PORT}/"
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
PICK = """
import sys, json, tkinter as tk
from tkinter import filedialog
sys.stdout.reconfigure(encoding="utf-8")
r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True)
if sys.argv[1] == "folder":
    f = filedialog.askdirectory(parent=r, title="اختار فولدر التسجيلات", mustexist=True)
    print(json.dumps([f] if f else []))
else:
    f = filedialog.askopenfilenames(parent=r, title="اختار التسجيلات", filetypes=[
        ("تسجيلات", " ".join("*" + k for k in sys.argv[2].split())), ("كل الملفات", "*.*")])
    print(json.dumps(list(f)))
"""

jobs, lock, wake = {}, threading.RLock(), threading.Condition()
state = {"paused": False, "speed": 0.0}      # speed: seconds of audio per second of work


# ---------- storage ----------

def write_atomic(path, text, encoding="utf-8"):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding)
    tmp.replace(path)


def save(jid, data):
    write_atomic(WORK / f"{jid}.json", json.dumps(data, ensure_ascii=False))


def load(jid):
    return json.loads((WORK / f"{jid}.json").read_text("utf-8"))


def save_queue():
    with lock:
        keep = [{k: v for k, v in j.items() if k not in ("stage", "progress")} for j in jobs.values()]
        write_atomic(QUEUE, json.dumps({"jobs": keep, **state}, ensure_ascii=False))


def restore():
    if not QUEUE.exists():
        return
    q = json.loads(QUEUE.read_text("utf-8"))
    state["paused"], state["speed"] = q.get("paused", False), q.get("speed", 0.0)
    for j in q["jobs"]:
        if j["state"] == "working" or (j["state"] == "ready" and not (WORK / f"{j['id']}.json").exists()):
            j["state"] = "waiting"
        jobs[j["id"]] = {**j, "stage": j.get("error", ""), "progress": 0}


# ---------- adding work ----------

def add(path, root=None):
    path = Path(path)
    st = path.stat()
    jid = hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
    with lock:
        if jid in jobs:
            if jobs[jid]["state"] == "error":
                jobs[jid].update(state="waiting", stage="", error="")
            return jid
        stem = pipeline.safe_name(path.stem).strip(" .") or "تسجيل"
        if root:
            where = Path(root) / RESULTS / path.parent.relative_to(root)
            target = where / f"{stem}.mp3"
        else:
            where, target = OUT, OUT / f"{stem} - قراءة.mp3"
        taken = {j["target"] for j in jobs.values()}
        base, n = target.stem, 1
        while str(target) in taken or (not root and target.exists()):
            n += 1
            target = where / f"{base} {n}.mp3"
        try:
            length = engine.probe(path)["duration"]
        except Exception:
            length = 0
        jobs[jid] = {"id": jid, "path": str(path), "name": path.name, "root": str(root) if root else "",
                     "group": str(path.parent.relative_to(Path(root).parent)) if root else "ملفات منفصلة",
                     "target": str(target), "length": round(length, 1), "state": "waiting",
                     "stage": "", "progress": 0}
    return jid


def add_folder(folder):
    folder = Path(folder)
    files = [f for f in folder.rglob("*") if f.suffix.lower() in KINDS and f.is_file() and RESULTS not in f.parts]
    return [add(f, folder) for f in sorted(files, key=lambda f: (str(f.parent), f.name))]


def accept(paths):
    """Add files and folders, then wake the worker."""
    ids = []
    for p in map(Path, paths):
        ids += add_folder(p) if p.is_dir() else [add(p)]
    save_queue()
    with wake:
        wake.notify_all()
    return ids


# ---------- doing the work ----------

def keep_awake(on):
    """Stop Windows sleeping in the middle of a long folder. The screen may still turn off."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 if on else 0))


SHORT = 2400                         # seconds: only such recordings are worked on two at a time, to spare memory
pace = {"audio": 0.0, "time": 0.0, "last": 0.0}


def next_job(second=False):
    """Take the next file. Files picked one by one come before a whole folder."""
    with lock:
        waiting = [j for j in jobs.values() if j["state"] == "waiting"]
        if second:                 # it cuts and saves while the first one listens
            busy = [j for j in jobs.values() if j["state"] == "working"]
            waiting = [j for j in waiting if 0 < j["length"] < SHORT] if busy and busy[0]["length"] < SHORT else []
        if state["paused"] or not waiting:
            return None
        j = min(waiting, key=lambda j: bool(j["root"]))
        j["state"] = "working"
        return j


def worker(second=False):
    while True:
        j = next_job(second)
        if j is None:
            keep_awake(False)
            with wake:
                wake.wait(5)
            continue
        keep_awake(True)
        began = time.time()

        def progress(stage, f):
            j["stage"], j["progress"] = stage, round(f, 3)
        try:
            data = pipeline.analyse(j["path"], progress)
            prepare(data)
            save(j["id"], data)
            count(j, data)
            if j["root"] and any(s["keep"] for s in data["sections"]):
                progress("بحفظ القراءة", 0)
                export(j, data)
            with lock:
                now = time.time()
                pace.update(audio=0.9 * pace["audio"] + data["duration"], last=now,
                            time=0.9 * pace["time"] + now - max(began, pace["last"]))
                state["speed"] = pace["audio"] / max(1, pace["time"])
            j["state"], j["stage"] = "ready", ""
        except Exception as e:
            traceback.print_exc()
            j["state"] = "error"
            j["stage"] = j["error"] = f"ماقدرتش أكمّل الملف ده: {e}"
        try:
            save_queue()
            if j["root"]:
                summary(j["root"])
        except Exception:
            traceback.print_exc()


def prepare(data):
    for s in data["sections"]:
        s["keep"], s["title"] = not s["fatiha"], pipeline.title(s)


def count(j, data):
    keep = [s for s in data["sections"] if s["keep"]]
    j.update(length=round(data["duration"], 1), kept=round(sum(s["end"] - s["start"] for s in keep), 1),
             titles=[s["title"] for s in keep])


def clean(sections, duration):
    """Accept only sensible limits from the screen."""
    out = []
    for s in sections:
        a, b = max(0.0, float(s["start"])), min(float(duration), float(s["end"]))
        if b - a >= 0.2:
            out.append({**s, "start": round(a, 2), "end": round(b, 2), "keep": bool(s["keep"])})
    out.sort(key=lambda s: s["start"])
    for p, q in zip(out, out[1:]):
        if q["start"] < p["end"]:
            raise ValueError("في مقطعين داخلين في بعض")
    return out


def clock(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02}:{t % 60:02}" if t >= 3600 else f"{t // 60}:{t % 60:02}"


def export(j, data):
    keep = [s for s in data["sections"] if s["keep"]]
    if not keep:
        raise ValueError("مفيش ولا مقطع متعلّم عليه")
    old = Path(j["target"])
    target = named(j, data)
    target.parent.mkdir(parents=True, exist_ok=True)
    pipeline.export(j["path"], keep, target)
    if target != old and j.get("saved"):
        old.unlink(missing_ok=True)
    j["saved"] = True
    return target


def improve(j, data, given):
    """The cut recording with the user's sound improvements, in a file of its own beside it."""
    fx = effects.settings(given)
    keep = [s for s in data["sections"] if s["keep"]]
    if not keep:
        raise ValueError("مفيش ولا مقطع متعلّم عليه")
    if effects.idle(fx):
        raise ValueError("ماغيّرتش أي حاجة في الصوت لسه")
    cut = Path(j["target"])
    target = cut.with_name(f"{cut.stem}{BETTER}.mp3")
    if any(o["target"] == str(target) for o in jobs.values()):
        raise ValueError("فيه تسجيل تاني بنفس الاسم ده")
    target.parent.mkdir(parents=True, exist_ok=True)
    with improving:
        try:
            pipeline.export(j["path"], keep, target, fx=fx, progress=lambda f: j.update(progress=round(f, 2)))
        finally:
            j["progress"] = 0
    j["fx"] = fx
    return target


def named(j, data):
    """Where to save: a recording called only by a number is named after its surahs."""
    old = Path(j["target"])
    name = j["root"] and pipeline.NUMBERED.fullmatch(Path(j["name"]).stem) and pipeline.surah_name(data["sections"], pipeline.tools()[0])
    if not name:
        return old
    with lock:
        taken, n, target = {o["target"] for o in jobs.values() if o is not j}, 1, old.with_name(f"{name}.mp3")
        while str(target) in taken or target != old and target.exists():
            n += 1
            target = old.with_name(f"{name} ({n}).mp3")
        j["target"] = str(target)
    return target


def summary(root):
    with writing:
        write_summary(root)


def write_summary(root):
    """One page inside the results folder that lists every recording."""
    base = Path(root) / RESULTS
    with lock:
        mine = [dict(j) for j in jobs.values() if j["root"] == root]
    base.mkdir(exist_ok=True)
    done = [j for j in mine if j["state"] in ("ready", "error")]
    rows, group = [], None
    e = html.escape
    for j in sorted(done, key=lambda j: (j["group"], j["name"])):
        if j["group"] != group:
            group = j["group"]
            rows.append(f'<tr class="g"><th colspan="4">{e(group)}</th></tr>')
        if j["state"] == "error":
            rows.append(f'<tr><td>{e(j["name"])}</td><td colspan="3">{e(j["stage"])}</td></tr>')
        elif not j.get("saved"):
            rows.append(f'<tr><td>{e(j["name"])}</td><td colspan="3">مالقيتش فيه قراءة واضحة</td></tr>')
        else:
            own, now = Path(j["name"]).stem.strip(), Path(j["target"]).stem
            name = e(now if pipeline.NUMBERED.fullmatch(own) else own)
            was = f" <small>({e(own)})</small>" if name != e(own) else ""
            link = quote(str(Path(j["target"]).relative_to(base)).replace("\\", "/"))
            rows.append(f'<tr><td><a href="{link}">{name}</a>{was}</td><td>{e("، ".join(j["titles"]))}</td>'
                        f'<td class="n">{clock(j["length"])}</td><td class="n">{clock(j["kept"])}</td></tr>')
    ok = [j for j in done if j.get("saved")]
    page = f"""<!DOCTYPE html><html lang="ar" dir="rtl"><meta charset="utf-8"><title>ملخص النتايج</title>
<style>body{{font:16px/1.6 "Segoe UI",Tahoma,sans-serif;margin:24px auto;max-width:1150px;padding:0 16px;color:#16211e;background:#f3f5f4}}
table{{width:100%;border-collapse:collapse;background:#fff}}td,th{{padding:8px 12px;border-bottom:1px solid #d9e0dd;text-align:start;vertical-align:top}}
.g th{{background:#dcece7}}.n{{font-variant-numeric:tabular-nums;white-space:nowrap}}a{{color:#0d6653}}</style>
<h1>ملخص النتايج</h1><p>خلص {len(done)} من {len(mine)} تسجيل. القراءة بعد القص {sum(j["kept"] for j in ok) / 3600:.1f} ساعة
من {sum(j["length"] for j in done) / 3600:.1f} ساعة.</p>
<p>اسم السورة والآيات تقريبي. القص آلي، فاسمع كل ملف قبل ما تستخدمه.</p>
<table><tr><th>التسجيل</th><th>القراءة</th><th>الأصل</th><th>بعد القص</th></tr>{"".join(rows)}</table>
<p>نص المصحف من <a href="https://tanzil.net">Tanzil Project</a></p></html>"""
    write_atomic(base / SUMMARY, page)


making, writing, improving = threading.Lock(), threading.Lock(), threading.Lock()


def listenable(j):
    """A file the browser can play and seek in exactly. Made when first asked for."""
    src = Path(j["path"])
    if src.suffix.lower() == ".mp3" and engine.steady_mp3(src):
        return src
    f = WORK / f"{j['id']}.mp3"
    with making:
        if not f.exists():
            pipeline.export(src, [{"start": 0, "end": load(j["id"])["duration"]}], f, fade_in=0.001, fade_out=0.001, preview=True)
            old = sorted((p for p in WORK.glob("*.mp3") if p != f), key=lambda p: p.stat().st_mtime)
            for p in old[:-9]:             # keep the last ten; the rest can be made again
                try:
                    p.unlink()
                except OSError:
                    pass
    return f


# ---------- screen ----------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json; charset=utf-8", extra=()):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def audio(self, path):
        size = path.stat().st_size
        a, b, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            x, _, y = rng[6:].partition("-")
            if x:
                a, b = int(x), min(int(y) if y else size - 1, size - 1)
            else:
                a = max(0, size - int(y))
            code = 206
            if a > b:
                return self.send(416, b"", extra=[("Content-Range", f"bytes */{size}")])
        self.send_response(code)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(a)
            left = b - a + 1
            while left:
                part = f.read(min(left, 1 << 18))
                if not part:
                    break
                self.wfile.write(part)
                left -= len(part)

    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.send(403, {"error": "host"})
        p = urlparse(self.path).path.strip("/").split("/")
        try:
            if p == [""]:
                return self.send(200, (ROOT / "screen.html").read_bytes(), "text/html; charset=utf-8")
            if p == ["jobs"]:
                with lock:
                    show = [{**{k: v for k, v in j.items() if k not in ("path", "target", "root")},
                             "as": Path(j["target"]).stem if j.get("saved") and pipeline.NUMBERED.fullmatch(Path(j["name"]).stem) else ""}
                            for j in jobs.values()]
                return self.send(200, {"jobs": show, **state})
            if len(p) == 2 and p[1] in jobs:
                if p[0] == "job":
                    d = load(p[1])
                    for k in ("words", "file"):
                        d.pop(k, None)
                    return self.send(200, d)
                if p[0] == "audio":
                    return self.audio(listenable(jobs[p[1]]))
            self.send(404, {"error": "مش موجود"})
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def do_POST(self):
        # The custom header keeps other web pages from driving the tool.
        if self.headers.get("Host") not in HOSTS or self.headers.get("X-Cutter") != "1":
            return self.send(403, {"error": "host"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        p = urlparse(self.path).path.strip("/").split("/")
        j = jobs.get(p[1]) if len(p) == 2 else None
        try:
            if p[0] == "pick":
                r = subprocess.run([sys.executable.replace("pythonw", "python"), "-c", PICK, p[1], " ".join(KINDS)],
                                   capture_output=True, encoding="utf-8",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return self.send(200, accept(json.loads(r.stdout or "[]")))
            if p == ["add"]:
                return self.send(200, accept(body["paths"]))
            if p == ["pause"]:
                state["paused"] = bool(body["on"])
                save_queue()
                with wake:
                    wake.notify_all()
                return self.send(200, {})
            if p == ["quit"]:
                save_queue()
                self.send(200, {})
                threading.Timer(0.3, os._exit, [0]).start()
                return
            if j and p[0] == "folder":
                t = Path(j["target"])
                subprocess.Popen(f'explorer /select,"{t}"' if t.exists() else ["explorer", str(OUT)])
                return self.send(200, {})
            if j and p[0] == "retry":
                j.update(state="waiting", stage="", error="")
                return self.send(200, accept([]))
            if j and p[0] == "try":
                return self.send(200, effects.sample(j["path"], max(0.0, float(body["at"])), 15, effects.settings(body["fx"])), "audio/wav")
            if j and p[0] == "improve":
                target = improve(j, load(p[1]), body["fx"])
                save_queue()
                return self.send(200, {"file": target.name})
            if j and p[0] in ("save", "export"):
                with lock:
                    d = load(p[1])
                    if p[0] == "save":
                        old = {s["id"]: s for s in d["sections"]}
                        d["sections"] = [{**old.get(s["id"], {}), **s} for s in clean(body["sections"], d["duration"])]
                        save(p[1], d)
                    count(j, d)
                target = export(j, d) if p[0] == "export" else None
                save_queue()
                if target and j["root"]:
                    summary(j["root"])
                return self.send(200, {"file": target.name} if target else {})
            self.send(404, {"error": "مش موجود"})
        except ConnectionError:
            self.close_connection = True
        except Exception as e:
            traceback.print_exc()
            self.send(400, {"error": str(e)})


class Server(ThreadingHTTPServer):
    allow_reuse_address = False      # two copies must not share the port on Windows
    daemon_threads = True

    def handle_error(self, request, address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a closed tab is not a fault
            super().handle_error(request, address)


def show():
    """A window of its own where Edge or Chrome is installed, else a browser tab."""
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        for exe in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            f = Path(os.environ.get(base, "")) / exe
            if f.exists():
                subprocess.Popen([str(f), f"--app={URL}"])
                return
    webbrowser.open(URL)


def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if sys.stdout is None or sys.stderr is None:      # started without a console
        sys.stdout = sys.stderr = open(WORK / "log.txt", "a", encoding="utf-8", buffering=1)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    quiet = "--no-browser" in sys.argv
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:                                   # already running: hand over and show it
        if paths:
            r = urllib.request.Request(URL + "add", json.dumps({"paths": paths}).encode(), {"X-Cutter": "1"})
            urllib.request.urlopen(r, timeout=300).read()
        if not quiet:
            show()
        return
    if os.name == "nt":                               # stay out of the way of other programs
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    restore()
    if paths:
        accept(paths)
    for second in (False, True):
        threading.Thread(target=worker, args=(second,), daemon=True).start()
    if not quiet:
        threading.Timer(0.5, show).start()
    print(URL, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
