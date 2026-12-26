"""Rebuild facexlib-0.3.0 wheel: strip numba/filterpy and patch JIT in data_association.py.

Same approach as _rebuild_gradio_4400_strip_pins.py in D:\\USERFILES\\A1111\\whl.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
import base64
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "facexlib-0.3.0-py3-none-any.whl"
SRC_ZIP_URL = "https://github.com/xinntao/facexlib/archive/refs/tags/v0.3.0.zip"


def main() -> None:
    print("Downloading facexlib v0.3.0 source from GitHub:", SRC_ZIP_URL)
    req = Request(SRC_ZIP_URL, headers={"User-Agent": "A1111-facexlib-rebuild"})
    with urlopen(req, timeout=120) as resp:
        src_bytes = resp.read()

    src_zip = zipfile.ZipFile(io.BytesIO(src_bytes))
    facexlib_files: dict[str, bytes] = {}

    prefix = "facexlib-0.3.0/facexlib/"
    for name in src_zip.namelist():
        if name.startswith(prefix) and not name.endswith("/"):
            rel_name = name[len("facexlib-0.3.0/"):]
            content = src_zip.read(name)

            # Patch data_association.py to remove numba dependency
            if rel_name == "facexlib/tracking/data_association.py":
                text = content.decode("utf-8")
                text = text.replace(
                    "from numba import jit",
                    "try:\n    from numba import jit\nexcept ImportError:\n    def jit(*args, **kwargs):\n        def decorator(func):\n            return func\n        return decorator if not args or not callable(args[0]) else args[0]",
                )
                content = text.encode("utf-8")
                print("Patched facexlib/tracking/data_association.py (numba dependency removed)")

            facexlib_files[rel_name] = content

    facexlib_files["facexlib/version.py"] = b"__version__ = '0.3.0'\n__gitsha__ = 'unknown'\n"

    # Construct .dist-info
    metadata = """Metadata-Version: 2.1
Name: facexlib
Version: 0.3.0
Summary: Basic face library (Python 3.14 compatible, numba/filterpy-free build)
Home-page: https://github.com/xinntao/facexlib
Author: Xintao Wang
Author-email: xintao.wang@outlook.com
License: Apache License 2.0
Classifier: Development Status :: 4 - Beta
Classifier: License :: OSI Approved :: Apache Software License
Classifier: Operating System :: OS Independent
Classifier: Programming Language :: Python :: 3
Requires-Dist: numpy
Requires-Dist: opencv-python
Requires-Dist: Pillow
Requires-Dist: scipy
Requires-Dist: tqdm

# FaceXLib (Custom Python 3.14 universal build)
Modified to strip numba and filterpy pinned requirements.
"""
    wheel_info = """Wheel-Version: 1.0
Generator: bdist_wheel_custom
Root-Is-Purelib: true
Tag: py3-none-any
"""
    top_level = "facexlib\n"
    entry_points = ""

    dist_info = "facexlib-0.3.0.dist-info"
    facexlib_files[f"{dist_info}/METADATA"] = metadata.encode("utf-8")
    facexlib_files[f"{dist_info}/WHEEL"] = wheel_info.encode("utf-8")
    facexlib_files[f"{dist_info}/top_level.txt"] = top_level.encode("utf-8")
    facexlib_files[f"{dist_info}/entry_points.txt"] = entry_points.encode("utf-8")

    # Generate RECORD
    record_lines = []
    for path, data in facexlib_files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("latin1").rstrip("=")
        record_lines.append(f"{path},sha256={digest},{len(data)}")
    record_lines.append(f"{dist_info}/RECORD,,")
    facexlib_files[f"{dist_info}/RECORD"] = "\n".join(record_lines).encode("utf-8")

    print(f"Writing wheel to {OUT}...")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for path, data in sorted(facexlib_files.items()):
            zout.writestr(path, data)

    OUT.write_bytes(buf.getvalue())
    print(f"Successfully built: {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
