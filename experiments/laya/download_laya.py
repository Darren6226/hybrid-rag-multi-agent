"""Download laya-multilingual into a plain local directory (avoids Windows symlink privilege errors)."""

from pathlib import Path

from huggingface_hub import snapshot_download

TARGET = Path(__file__).resolve().parents[2] / "models" / "laya-multilingual"

path = snapshot_download(
    "convaiinnovations/laya-multilingual",
    local_dir=str(TARGET),
    endpoint="https://hf-mirror.com",
    allow_patterns=[
        "rl_agent_config.json",
        "model.safetensors",
        "tokenizer/*",
        "encoder/*",
    ],
    max_workers=4,
)
print("downloaded to:", path)
