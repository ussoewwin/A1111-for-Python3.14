"""Diff Gradio 3.41.2 HF wheel vs PyPI sdist/wheel for Python 3.13 patches."""
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

ref = Path(r"D:\USERFILES\A1111\whl\_gradio_313_ref.whl")
pypi_path = Path(r"D:\USERFILES\A1111\whl\_gradio_pypi_ref.whl")
report = Path(r"D:\USERFILES\A1111\whl\_gradio_313_vs_pypi.txt")

if not pypi_path.is_file() or pypi_path.stat().st_size < 1000:
    # Prefer official py3-none-any wheel
    url = "https://files.pythonhosted.org/packages/py3/g/gradio/gradio-3.41.2-py3-none-any.whl"
    print("downloading", url)
    data = urlopen(url, timeout=120).read()
    pypi_path.write_bytes(data)
    print("saved", pypi_path, len(data))

lines = []
with zipfile.ZipFile(ref) as a, zipfile.ZipFile(pypi_path) as b:
    an = set(a.namelist())
    bn = set(b.namelist())
    lines.append(f"only_in_hf={sorted(an - bn)[:50]}")
    lines.append(f"only_in_pypi={sorted(bn - an)[:50]}")
    common = sorted(an & bn)
    changed = []
    for n in common:
        if n.endswith("/"):
            continue
        ha = hashlib.sha256(a.read(n)).hexdigest()
        hb = hashlib.sha256(b.read(n)).hexdigest()
        if ha != hb:
            changed.append(n)
    lines.append(f"changed_count={len(changed)}")
    for n in changed:
        lines.append(f"CHANGED {n}")
        # show small text diffs summary
        if n.endswith((".py", "METADATA", "WHEEL", ".txt", ".md")):
            ta = a.read(n).decode("utf-8", errors="replace").splitlines()
            tb = b.read(n).decode("utf-8", errors="replace").splitlines()
            # simple line-level: first differing lines
            maxi = max(len(ta), len(tb))
            diffs = 0
            for i in range(maxi):
                la = ta[i] if i < len(ta) else "<EOF>"
                lb = tb[i] if i < len(tb) else "<EOF>"
                if la != lb:
                    lines.append(f"  L{i+1} HF: {la[:200]}")
                    lines.append(f"  L{i+1} PY: {lb[:200]}")
                    diffs += 1
                    if diffs >= 8:
                        lines.append("  ...")
                        break

report.write_text("\n".join(lines), encoding="utf-8")
print(report)
print("changed", len(changed))
for n in changed[:30]:
    print(n)
