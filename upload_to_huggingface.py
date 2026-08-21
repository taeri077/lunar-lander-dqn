# -*- coding: utf-8 -*-
"""
Hugging Face Model Uploader Script
Uploads LunarLander-v3 DQN Model Checkpoint, Config, and Model Card to Hugging Face Hub.
"""

import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, login

def upload_model(
    repo_id: str = "Taeri077/lunar-lander-dqn",
    token: str = None
):
    if not token:
        token = os.environ.get("HF_TOKEN")
        
    if not token:
        print("❌ Error: Hugging Face token is missing.")
        sys.exit(1)

    print("=" * 60)
    print(f"🚀 [HUGGING FACE UPLOAD] Initializing API...")
    print(f"• Target Repo: https://huggingface.co/{repo_id}")
    print("=" * 60)

    api = HfApi(token=token)

    # 1. Create Repository (if not exists)
    print("📦 [1/3] Creating/Checking repository on Hugging Face...")
    repo_url = api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print(f"✔ Repository Ready: {repo_url}")

    # 2. Upload Files
    files_to_upload = [
        ("checkpoints/best_model.pth", "best_model.pth"),
        ("config.json", "config.json"),
        ("README.md", "README.md"),
        ("evaluate.py", "evaluate.py"),
        ("dqn_agent.py", "dqn_agent.py")
    ]

    print("\n📤 [2/3] Uploading model artifacts...")
    for local_path, repo_path in files_to_upload:
        if os.path.exists(local_path):
            print(f"  ⬆️ Uploading '{local_path}' -> '{repo_path}'...")
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {repo_path} - LunarLander-v3 DQN Model"
            )
            print(f"  ✔ Successfully uploaded: {repo_path}")
        else:
            print(f"  ⚠️ Warning: Local file '{local_path}' not found, skipping.")

    print("\n🎉 [3/3] ALL ARTIFACTS UPLOADED SUCCESSFULLY!")
    print(f"🌐 Model Hub URL: https://huggingface.co/{repo_id}")
    print("=" * 60)

if __name__ == "__main__":
    token = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HF_TOKEN")
    repo = sys.argv[2] if len(sys.argv) > 2 else "Taeri077/lunar-lander-dqn"
    upload_model(repo_id=repo, token=token)
