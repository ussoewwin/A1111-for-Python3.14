"""Upload facexlib-0.3.0-py3-none-any.whl as for-Python3.14 HF model repo."""
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo

REPO_ID = "ussoewwin/facexlib"
WHEEL = Path(r"D:\USERFILES\A1111\whl\facexlib-0.3.0-py3-none-any.whl")


def main() -> None:
    if not WHEEL.is_file():
        raise SystemExit(f"missing wheel: {WHEEL}")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        # Check system token path if not in env
        token_path = Path(r"D:\USERFILES\MyDocuments\HuggingFace\token")
        if token_path.is_file():
            token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit("HF_TOKEN / HUGGING_FACE_HUB_TOKEN not set and token file not found")
    api = HfApi(token=token)
    create_repo(REPO_ID, repo_type="model", exist_ok=True, private=False, token=token)
    api.upload_file(
        path_or_fileobj=str(WHEEL),
        path_in_repo=WHEEL.name,
        repo_id=REPO_ID,
        repo_type="model",
    )
    print(f"uploaded: https://huggingface.co/{REPO_ID}/tree/main")
    print(f"wheel: https://huggingface.co/{REPO_ID}/resolve/main/{WHEEL.name}")


if __name__ == "__main__":
    main()
