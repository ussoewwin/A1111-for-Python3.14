"""Upload gradio-3.41.2-py3-none-any.whl as for-Python3.14 HF model repo."""
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo

REPO_ID = "ussoewwin/gradio3.41.2-for-Python3.14"
WHEEL = Path(r"D:\USERFILES\A1111\whl\gradio-3.41.2-py3-none-any.whl")
README = Path(r"D:\USERFILES\A1111\whl\_gradio_314_README.md")


def main() -> None:
    if not WHEEL.is_file():
        raise SystemExit(f"missing wheel: {WHEEL}")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN / HUGGING_FACE_HUB_TOKEN not set")
    api = HfApi(token=token)
    create_repo(REPO_ID, repo_type="model", exist_ok=True, private=False, token=token)
    api.upload_file(
        path_or_fileobj=str(README),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
    )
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
