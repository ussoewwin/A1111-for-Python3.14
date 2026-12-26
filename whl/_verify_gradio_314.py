"""Install Gradio 3.41.2 wheel on Python 3.14 and smoke-import."""
import subprocess
import sys
from pathlib import Path

whl = Path(r"D:\USERFILES\A1111\whl\gradio-3.41.2-py3-none-any.whl")
py = sys.executable
print("python", sys.version)
subprocess.check_call(
    [py, "-m", "pip", "install", str(whl), "--force-reinstall"],
)
import gradio as gr  # noqa: E402

print("gradio", gr.__version__)
print("ok")
