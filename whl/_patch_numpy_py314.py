"""Patch numpy 1.26.4 metadata for CPython 3.14 wheel builds."""
from __future__ import annotations

import pathlib
import re
import sys


def patch_text(path: pathlib.Path, patterns: list[tuple[str, str]]) -> bool:
    text = path.read_text(encoding="utf-8")
    original = text
    for old, new in patterns:
        text = re.sub(old, new, text, count=1, flags=re.M)
    if text != original:
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"patched: {path}")
        return True
    print(f"unchanged: {path}")
    return False


def main() -> int:
    src = pathlib.Path(sys.argv[1])
    changed = False

    pyproject = src / "pyproject.toml"
    if pyproject.is_file():
        changed |= patch_text(
            pyproject,
            [
                (r'requires-python\s*=\s*">=3\.9,<3\.13"', 'requires-python = ">=3.9,<3.15"'),
                (r'requires-python\s*=\s*">=3\.9,<3\.14"', 'requires-python = ">=3.9,<3.15"'),
                # numpy 1.26.4 pins meson-python<0.16; allow current pure-Python wheels for 3.14 builds
                (
                    r'"meson-python>=0\.15\.0,<0\.16\.0"',
                    '"meson-python>=0.15.0"',
                ),
            ],
        )

    setup_cfg = src / "setup.cfg"
    if setup_cfg.is_file():
        changed |= patch_text(
            setup_cfg,
            [
                (r"python_requires\s*=\s*>=3\.9,<3\.13", "python_requires = >=3.9,<3.15"),
                (r"python_requires\s*=\s*>=3\.9,<3\.14", "python_requires = >=3.9,<3.15"),
            ],
        )

    # numpy/__init__.py may also guard versions in older releases; keep best-effort.
    init_py = src / "numpy" / "__init__.py"
    if init_py.is_file():
        text = init_py.read_text(encoding="utf-8")
        # No hard fail if absent; only patch known tight checks if present.
        if "sys.version_info[:2] >= (3, 13)" in text or "sys.version_info[:2] > (3, 12)" in text:
            text2 = text.replace(
                "sys.version_info[:2] >= (3, 13)",
                "sys.version_info[:2] >= (3, 15)",
            ).replace(
                "sys.version_info[:2] > (3, 12)",
                "sys.version_info[:2] > (3, 14)",
            )
            if text2 != text:
                init_py.write_text(text2, encoding="utf-8", newline="\n")
                print(f"patched: {init_py}")
                changed = True

    if not changed:
        print("warning: no metadata files needed change (may already be patched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
