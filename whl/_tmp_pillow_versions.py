import sys
print(sys.version)
import subprocess
r = subprocess.run(
    [sys.executable, "-m", "pip", "index", "versions", "pillow"],
    capture_output=True,
    text=True,
)
print(r.stdout or r.stderr)
