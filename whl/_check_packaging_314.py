import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

url = "https://huggingface.co/ussoewwin/packaging-25.0-py3-none-any/resolve/main/packaging-25.0-py3-none-any.whl"
local = Path(r"D:\USERFILES\A1111\whl\_packaging_25_ref.whl")
if not local.exists() or local.stat().st_size < 1000:
    data = urlopen(url).read()
    local.write_bytes(data)
    print("downloaded", len(data))
else:
    print("cached", local.stat().st_size)

with zipfile.ZipFile(local) as z:
    meta_names = [n for n in z.namelist() if n.endswith("METADATA")]
    print("meta", meta_names)
    text = z.read(meta_names[0]).decode("utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith(("Name:", "Version:", "Requires-Python:", "Summary:")):
            print(line)

# smoke on current interpreter (3.14 venv)
import packaging
import packaging.version
print("import_ok", packaging.__version__)
print("parse", packaging.version.parse("1.2.3"))
