"""Upload rebuilt gradio-3.41.2 wheel to ussoewwin/gradio3.41.2."""
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "ussoewwin/gradio3.41.2"
WHEEL = Path(r"D:\USERFILES\A1111\whl\gradio-3.41.2-py3-none-any.whl")


def main() -> None:
    if not WHEEL.is_file():
        raise SystemExit(f"missing wheel: {WHEEL}")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN / HUGGING_FACE_HUB_TOKEN not set")
    api = HfApi(token=token)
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
