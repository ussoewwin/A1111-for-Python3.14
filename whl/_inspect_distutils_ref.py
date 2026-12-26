import urllib.request
import zipfile
from pathlib import Path

url = "https://huggingface.co/ussoewwin/distutils-3.12.0-py3-none-any/resolve/main/distutils-3.12.0-py3-none-any.whl"
out = Path(r"D:\USERFILES\A1111\whl\_distutils_312_ref.whl")
urllib.request.urlretrieve(url, out)
with zipfile.ZipFile(out) as z:
    print("\n".join(z.namelist()))
    print("---METADATA---")
    meta = next(n for n in z.namelist() if n.endswith("METADATA"))
    print(z.read(meta).decode())
    for n in z.namelist():
        if n.endswith(".py"):
            print(f"---{n}---")
            print(z.read(n).decode())
