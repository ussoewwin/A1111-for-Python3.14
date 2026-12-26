"""Inspect Gradio 3.13 reference wheel for Requires-Python / 3.13 patches."""
import re
import zipfile
from pathlib import Path

whl = Path(r"D:\USERFILES\A1111\whl\_gradio_313_ref.whl")
out = Path(r"D:\USERFILES\A1111\whl\_gradio_313_inspect.txt")
lines = []
with zipfile.ZipFile(whl) as z:
    names = z.namelist()
    lines.append(f"files={len(names)}")
    meta_names = [n for n in names if n.endswith("METADATA") or n.endswith("WHEEL")]
    for n in meta_names:
        lines.append(f"=== {n} ===")
        lines.append(z.read(n).decode("utf-8", errors="replace"))
    # Search for python version pins / 3.13 mentions in text files
    hits = []
    for n in names:
        if not n.endswith((".py", ".txt", ".md", "METADATA", "WHEEL")):
            continue
        try:
            text = z.read(n).decode("utf-8", errors="replace")
        except Exception:
            continue
        if re.search(r"3\.13|Requires-Python|python_requires|sys\.version", text):
            for i, line in enumerate(text.splitlines(), 1):
                if re.search(r"3\.13|Requires-Python|python_requires|version_info", line):
                    hits.append(f"{n}:{i}:{line.strip()}")
    lines.append("=== hits ===")
    lines.extend(hits[:200])
    lines.append(f"hit_count={len(hits)}")
out.write_text("\n".join(lines), encoding="utf-8")
print(out)
print("hits", len(hits))
print("\n".join(hits[:40]))
