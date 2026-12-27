r"""Make dist\QuranCutter.zip: a copy for people who have neither Python nor the model.

Run with the tool's own environment:  .venv\Scripts\python packaging\build.py
"""
import os
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = ROOT / "dist"
STAGE = DIST / "QuranCutter"
FILES = STAGE / "files"
BASE = Path(sys.base_prefix)
SITE = ROOT / ".venv" / "Lib" / "site-packages"

APP = ["app.py", "effects.py", "engine.py", "matcher.py", "pipeline.py", "screen.html", "icon.ico", "README.md"]
SKIP_LIB = {"site-packages", "test", "idlelib", "ensurepip", "turtledemo", "__pycache__"}
SKIP_SITE = {"pip", "hf_xet", "__pycache__"}


def ignore(top, names):
    """Skip the given names at the top of a tree, and caches everywhere."""
    def check(folder, entries):
        here = {n for n in entries if n in names or n.split("-")[0] in names} if Path(folder) == top else set()
        return here | {n for n in entries if n == "__pycache__" or n.endswith(".pyc")}
    return check


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    python, app = FILES / "python", FILES / "app"
    python.mkdir(parents=True)
    app.mkdir()

    for name in ("python.exe", "pythonw.exe", "python3.dll", "python313.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copy2(BASE / name, python)
    # onnxruntime needs this one, and a new computer may not have it.
    shutil.copy2(Path(os.environ["SystemRoot"]) / "System32" / "msvcp140.dll", python)
    shutil.copytree(BASE / "DLLs", python / "DLLs", ignore=shutil.ignore_patterns("_test*", "*.pdb"))
    shutil.copytree(BASE / "tcl", python / "tcl")
    shutil.copytree(BASE / "Lib", python / "Lib", ignore=ignore(BASE / "Lib", SKIP_LIB))
    shutil.copytree(SITE, python / "Lib" / "site-packages", ignore=ignore(SITE, SKIP_SITE))
    # Fixed search path: ignores any other Python, and its settings, on the computer.
    (python / "python313._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\\app\n", "ascii")

    for name in APP:
        shutil.copy2(ROOT / name, app)
    shutil.copytree(ROOT / "data", app / "data")
    shutil.copytree(ROOT / "model", app / "model")

    shutil.copy2(HERE / "install.ps1", FILES)
    shutil.copy2(HERE / "Install.bat", STAGE)
    shutil.copy2(HERE / "اقرأني.txt", STAGE)

    target = DIST / "QuranCutter.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for f in sorted(STAGE.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(DIST))
    full = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file())
    shutil.rmtree(STAGE)
    print(f"{target}:{target.stat().st_size / 1e6:.0f} MB zipped, {full / 1e6:.0f} MB installed")


if __name__ == "__main__":
    main()
