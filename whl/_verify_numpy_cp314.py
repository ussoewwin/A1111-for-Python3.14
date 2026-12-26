import sys
import tempfile
import zipfile
from pathlib import Path

whl = Path(r"D:\USERFILES\A1111\whl\numpy-1.26.4-cp314-cp314-win_amd64.whl")
assert whl.is_file(), whl
print("python", sys.version)
print("wheel", whl.name, "bytes", whl.stat().st_size)

with zipfile.ZipFile(whl) as z:
    wheel = next(n for n in z.namelist() if n.endswith(".dist-info/WHEEL"))
    print(z.read(wheel).decode("utf-8"))
