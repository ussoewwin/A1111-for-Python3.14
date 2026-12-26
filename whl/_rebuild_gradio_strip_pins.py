"""Rebuild gradio-3.41.2 wheel: strip numpy/pillow/altair pins from METADATA."""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gradio-3.41.2-py3-none-any.whl"
BACKUP = ROOT / "_gradio_3412_before_numpy_unpin.whl"
HF_URL = (
    "https://huggingface.co/ussoewwin/gradio3.41.2/resolve/main/"
    "gradio-3.41.2-py3-none-any.whl"
)

# Requires-Dist: numpy~=1.0  -> Requires-Dist: numpy
# Requires-Dist: pillow<11.0,>=8.0 -> Requires-Dist: pillow
# Requires-Dist: altair<6.0,>=4.2.0 -> Requires-Dist: altair
# Also handles parenthesized form: numpy (~=1.0)
PINNED_REQ = re.compile(
    r"^(Requires-Dist:\s*)([Nn]umpy|[Pp]illow|[Aa]ltair)"
    r"(?:\s*(?:\([^)\n]*\)|[~!<>=][^\n;]*))?"
    r"(\s*;[^\n]*)?\s*$",
    re.MULTILINE,
)


def strip_pins(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []

    def repl(m: re.Match[str]) -> str:
        pkg = m.group(2)
        old = m.group(0).rstrip("\n")
        new = f"{m.group(1)}{pkg}"
        if m.group(3):
            new += m.group(3)
        if old != new:
            changes.append(f"{old} -> {new}")
        return new

    return PINNED_REQ.sub(repl, text), changes


def load_source_bytes() -> bytes:
    # Prefer original backup (pre-unpin), else HF, else local OUT.
    if BACKUP.is_file() and BACKUP.stat().st_size > 1000:
        print("using backup", BACKUP)
        return BACKUP.read_bytes()
    print("downloading", HF_URL)
    try:
        data = urlopen(HF_URL, timeout=180).read()
        if len(data) > 1000:
            return data
    except Exception as e:
        print("HF download failed:", e)
    local = ROOT / "gradio-3.41.2-py3-none-any.whl"
    if local.is_file():
        print("using local", local)
        return local.read_bytes()
    raise SystemExit("no source wheel")


def main() -> None:
    raw = load_source_bytes()
    if not BACKUP.is_file():
        BACKUP.write_bytes(raw)
        print("backup", BACKUP, len(raw))
    else:
        print("source bytes", len(raw))

    buf = io.BytesIO()
    changes_all: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zin, zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("METADATA"):
                text = data.decode("utf-8")
                new_text, changes = strip_pins(text)
                changes_all.extend(changes)
                data = new_text.encode("utf-8")
            new_info = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
            new_info.compress_type = zipfile.ZIP_DEFLATED
            new_info.external_attr = info.external_attr
            zout.writestr(new_info, data)

    OUT.write_bytes(buf.getvalue())
    print("wrote", OUT, OUT.stat().st_size)
    if not changes_all:
        print("WARNING: no Requires-Dist pins changed")
    else:
        for c in changes_all:
            print("CHANGE:", c)

    with zipfile.ZipFile(OUT) as z:
        meta = z.read("gradio-3.41.2.dist-info/METADATA").decode("utf-8")
    print("--- Requires-Dist (numpy/pillow/altair) ---")
    for line in meta.splitlines():
        if line.startswith("Requires-Dist:") and (
            "numpy" in line.lower()
            or "pillow" in line.lower()
            or "altair" in line.lower()
        ):
            print(line)


if __name__ == "__main__":
    main()
