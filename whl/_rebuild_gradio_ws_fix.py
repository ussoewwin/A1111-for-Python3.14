"""Rebuild gradio-3.41.2 wheel: WebSocketDisconnect fix + strip numpy/pillow/altair pins."""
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

PINNED_REQ = re.compile(
    r"^(Requires-Dist:\s*)([Nn]umpy|[Pp]illow|[Aa]ltair)"
    r"(?:\s*(?:\([^)\n]*\)|[~!<>=][^\n;]*))?"
    r"(\s*;[^\n]*)?\s*$",
    re.MULTILINE,
)

OLD_IMPORT = "from starlette.websockets import WebSocketState"
NEW_IMPORT = "from starlette.websockets import WebSocketDisconnect, WebSocketState"

OLD_RECEIVE = """            try:
                session_info = await asyncio.wait_for(
                    websocket.receive_json(), timeout=5
                )
            except AsyncTimeOutError:
                return

            event = Event(
                websocket, session_info["session_hash"], session_info["fn_index"]
            )"""

NEW_RECEIVE = """            try:
                session_info = await asyncio.wait_for(
                    websocket.receive_json(), timeout=5
                )
            except AsyncTimeOutError:
                return
            except WebSocketDisconnect:
                return

            event = Event(
                websocket, session_info["session_hash"], session_info["fn_index"]
            )"""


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


def patch_routes(text: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    if "WebSocketDisconnect" in text and "except WebSocketDisconnect:" in text:
        notes.append("routes.py already contains WebSocketDisconnect handler")
        return text, notes
    if OLD_IMPORT not in text:
        raise SystemExit("routes.py: expected WebSocketState import not found")
    if OLD_RECEIVE not in text:
        raise SystemExit("routes.py: expected receive_json block not found")
    text = text.replace(OLD_IMPORT, NEW_IMPORT, 1)
    text = text.replace(OLD_RECEIVE, NEW_RECEIVE, 1)
    notes.append("patched WebSocketDisconnect import + except in join_queue")
    return text, notes


def load_source_bytes() -> bytes:
    # Prefer pre-unpin backup (clean upstream-ish content), else HF, else local OUT.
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
    pin_changes: list[str] = []
    route_notes: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zin, zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("METADATA"):
                text = data.decode("utf-8")
                new_text, changes = strip_pins(text)
                pin_changes.extend(changes)
                data = new_text.encode("utf-8")
            elif info.filename.replace("\\", "/") == "gradio/routes.py":
                text = data.decode("utf-8")
                new_text, notes = patch_routes(text)
                route_notes.extend(notes)
                data = new_text.encode("utf-8")
            new_info = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
            new_info.compress_type = zipfile.ZIP_DEFLATED
            new_info.external_attr = info.external_attr
            zout.writestr(new_info, data)

    OUT.write_bytes(buf.getvalue())
    print("wrote", OUT, OUT.stat().st_size)
    for n in route_notes:
        print("ROUTES:", n)
    if not pin_changes:
        print("WARNING: no Requires-Dist pins changed (source may already be unpinned)")
    else:
        for c in pin_changes:
            print("CHANGE:", c)

    with zipfile.ZipFile(OUT) as z:
        routes = z.read("gradio/routes.py").decode("utf-8")
        meta = z.read("gradio-3.41.2.dist-info/METADATA").decode("utf-8")
    assert "WebSocketDisconnect" in routes
    assert "except WebSocketDisconnect:" in routes
    print("VERIFY: routes.py has WebSocketDisconnect handler")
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
