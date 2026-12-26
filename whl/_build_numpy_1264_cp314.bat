@echo off
setlocal EnableExtensions
set PY=D:\USERFILES\fp8e4m3\venv\Scripts\python.exe
set OUT=D:\USERFILES\A1111\whl
set WORK=D:\USERFILES\A1111\whl\_build_tmp_numpy1264
set VSVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VSVARS%" set VSVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
set TMP=%WORK%\tmp
set TEMP=%WORK%\tmp
set TMPDIR=%WORK%\tmp

call "%VSVARS%"
if errorlevel 1 (
  echo Failed to load vcvars64
  exit /b 1
)
set PATH=D:\USERFILES\fp8e4m3\venv\Scripts;%PATH%

if exist "%WORK%" rmdir /s /q "%WORK%"
mkdir "%WORK%"
mkdir "%TMP%"

echo === Install build tools from binary wheels ===
"%PY%" -m pip install -U pip setuptools wheel
if errorlevel 1 exit /b 1
"%PY%" -m pip install "Cython>=0.29.34,<3.1" --only-binary=:all:
if errorlevel 1 (
  echo Binary Cython under 3.1 failed; trying Cython 3.0.12 then any binary
  "%PY%" -m pip install "Cython==3.0.12" --only-binary=:all:
  if errorlevel 1 "%PY%" -m pip install Cython --only-binary=:all:
)
if errorlevel 1 exit /b 1
"%PY%" -m pip install "meson-python>=0.15.0" meson ninja pkgconfig
if errorlevel 1 exit /b 1

"%PY%" -c "import Cython; print('Cython', Cython.__version__)"
if errorlevel 1 exit /b 1
"%PY%" -c "import mesonpy; print('mesonpy ok')"
if errorlevel 1 exit /b 1
where cython
cython -V
if errorlevel 1 exit /b 1

echo === Download and extract numpy 1.26.4 (direct tarball, no build-deps) ===
curl -L -o "%WORK%\numpy-1.26.4.tar.gz" "https://files.pythonhosted.org/packages/source/n/numpy/numpy-1.26.4.tar.gz"
if errorlevel 1 exit /b 1
"%PY%" -c "import tarfile; tarfile.open(r'%WORK%\numpy-1.26.4.tar.gz').extractall(r'%WORK%')"
if errorlevel 1 exit /b 1

set SRC=%WORK%\numpy-1.26.4
if not exist "%SRC%\setup.py" (
  echo Extracted source not found
  dir /b "%WORK%"
  exit /b 1
)

"%PY%" "%OUT%\_patch_numpy_py314.py" "%SRC%"
if errorlevel 1 exit /b 1

echo === Build wheel with no build isolation ===
"%PY%" -m pip wheel "%SRC%" --no-binary=:all: --no-deps --no-build-isolation -w "%OUT%" -v
set RC=%ERRORLEVEL%

echo.
echo === Result ===
dir /b "%OUT%\numpy-1.26.4*cp314*.whl" 2>nul
dir /b "%OUT%\numpy-1.26.4*.whl" 2>nul
exit /b %RC%
