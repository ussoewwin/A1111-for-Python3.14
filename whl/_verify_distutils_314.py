"""Verify distutils 3.14 wheel install + StrictVersion import."""
import subprocess
import sys
from pathlib import Path

WHEEL = Path(r"D:\USERFILES\A1111\whl\distutils-3.14.0-py3-none-any.whl")
py = sys.executable
subprocess.check_call([py, "-m", "pip", "install", str(WHEEL), "--force-reinstall", "--no-deps"], stdout=subprocess.DEVNULL)
from distutils.version import StrictVersion  # noqa: E402
import distutils  # noqa: E402

print("python", sys.version.split()[0])
print("distutils.__version__", distutils.__version__)
print("StrictVersion ok", StrictVersion("1.2.3"))
print("wheel", WHEEL, "size", WHEEL.stat().st_size)
