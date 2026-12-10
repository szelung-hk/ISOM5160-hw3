#!/usr/bin/env python3
"""
Upload the winning fine-tuned model folder to the Hugging Face Hub.

IMPORTANT: Do NOT include this file or any Hugging Face token in your Canvas
submission zip! Prefer setting the HF_TOKEN environment variable rather than
hardcoding a token in source code.
"""

import os
from huggingface_hub import HfApi

# Module-level constants
PATCH_VERSION = "Patch v1.0"
REPO_ID = "YOUR_HF_USERNAME/isom5160-web-attack-detector"
MODEL_FOLDER = "./models/roberta/best_model"  # or ./models/distilbert/best_model


def upload_model(repo_id: str = REPO_ID, folder_path: str = MODEL_FOLDER) -> None:
    """
    Create (if needed) and upload a local fine-tuned model folder to the Hub.

    Parameters:
        repo_id (str): Target Hugging Face model repository ID.
        folder_path (str): Local directory containing the saved fine-tuned model.

    Returns:
        None
    """
    if repo_id.startswith("YOUR_HF_USERNAME/"):
        raise ValueError("Update REPO_ID with your Hugging Face username before uploading.")
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(
            f"Model folder not found: '{folder_path}'. Run finetune.py first."
        )

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError(
            "HF_TOKEN environment variable is not set. "
            "In PowerShell run: $env:HF_TOKEN='hf_...'; python upload_model.py"
        )

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, exist_ok=True)
    api.upload_folder(
        folder_path=folder_path,
        repo_id=repo_id,
        repo_type="model",
    )


def main() -> None:
    """
    Entry point: upload the selected fine-tuned model folder to Hugging Face Hub.

    Parameters:
        None

    Returns:
        None
    """
    print(f"ISOM5160 Homework 3 -- Model Upload ({PATCH_VERSION})")
    try:
        upload_model()
        print(f"Uploaded '{MODEL_FOLDER}' to https://huggingface.co/{REPO_ID}")
    except Exception as exc:
        print(f"ERROR: Upload failed: {exc}")


if __name__ == "__main__":
    main()
