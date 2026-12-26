@echo off
set PY=D:\USERFILES\fp8e4m3\venv\Scripts\python.exe
"%PY%" -m pip install ^
  gradio-client==0.5.0 ^
  aiofiles==23.2.1 ^
  altair==5.5.0 ^
  ffmpy ^
  httpx ^
  importlib-resources ^
  jinja2 ^
  "markupsafe==2.1.5" ^
  pydantic==2.10.6 ^
  python-multipart ^
  pydub ^
  semantic-version==2.10.0 ^
  typing-extensions ^
  uvicorn ^
  websockets==11.0.3 ^
  pillow ^
  pandas ^
  pyyaml ^
  orjson
if errorlevel 1 exit /b 1
"%PY%" D:\USERFILES\A1111\whl\_print_gradio_ver.py
