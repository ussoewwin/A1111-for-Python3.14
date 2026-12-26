import hashlib
import os
from pathlib import Path

p = Path(r"D:\USERFILES\A1111\whl\gradio-3.41.2-py3-none-any.whl")
r = Path(r"D:\USERFILES\A1111\whl\_gradio_pypi_ref.whl")
print("HF_TOKEN", "set" if os.environ.get("HF_TOKEN") else "unset")
print("HUGGING_FACE_HUB_TOKEN", "set" if os.environ.get("HUGGING_FACE_HUB_TOKEN") else "unset")
print("local", p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
if r.exists():
    print("pypi ", r.stat().st_size, hashlib.sha256(r.read_bytes()).hexdigest())
    print("identical", p.read_bytes() == r.read_bytes())
else:
    print("pypi missing")
