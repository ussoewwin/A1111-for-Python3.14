"""Rebuild gradio-4.40.0 wheel: strip numpy/pillow/altair pins from METADATA.

Same approach as _rebuild_gradio_strip_pins.py for 3.41.2.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gradio-4.40.0-py3-none-any.whl"
BACKUP = ROOT / "_gradio_4400_upstream_original.whl"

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


def find_wheel_url() -> str:
    req = Request(
        "https://pypi.org/pypi/gradio/4.40.0/json",
        headers={"User-Agent": "A1111-gradio-rebuild"},
    )
    with urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for u in data["urls"]:
        if u["packagetype"] == "bdist_wheel" and u["filename"].endswith(
            "py3-none-any.whl"
        ):
            return u["url"]
    raise SystemExit("no py3-none-any wheel for gradio 4.40.0")


def load_source_bytes() -> bytes:
    if BACKUP.is_file() and BACKUP.stat().st_size > 1000:
        print("using backup", BACKUP)
        return BACKUP.read_bytes()
    url = find_wheel_url()
    print("downloading", url)
    req = Request(url, headers={"User-Agent": "A1111-gradio-rebuild"})
    with urlopen(req, timeout=300) as resp:
        data = resp.read()
    if len(data) < 1000:
        raise SystemExit("download too small")
    BACKUP.write_bytes(data)
    print("backup", BACKUP, len(data))
    return data


def main() -> None:
    raw = load_source_bytes()
    print("source bytes", len(raw))

    buf = io.BytesIO()
    changes_all: list[str] = []
    meta_path = None
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zin, zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("METADATA"):
                meta_path = info.filename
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

    if not meta_path:
        raise SystemExit("METADATA not found")
    with zipfile.ZipFile(OUT) as z:
        meta = z.read(meta_path).decode("utf-8")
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
