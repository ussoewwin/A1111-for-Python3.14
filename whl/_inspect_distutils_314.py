import zipfile
from pathlib import Path

whl = Path(r"D:\USERFILES\A1111\whl\distutils-3.14.0-py3-none-any.whl")
with zipfile.ZipFile(whl) as z:
    print("\n".join(z.namelist()))
    print("--- METADATA ---")
    print(z.read("distutils-3.14.0.dist-info/METADATA").decode())
