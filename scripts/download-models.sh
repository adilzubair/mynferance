#!/bin/sh
# Download the model mynf runs and its DFlash2 draft model into the Hugging Face cache, where mynf finds them.
#   unsloth/Qwen4-35B-A3B-GGUF, UD-Q4_K_XL shards   ~36 GB
#   RadixArk/Qwen4-35B-A3B-Dflash2                  ~1.5 GB
# Set HF_HOME or HF_HUB_CACHE to use another cache location; mynf honours both.
# usage: scripts/download-models.sh [--no-draft]
set -e

if command -v hf >/dev/null 2>&1; then
    HF=hf
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF=huggingface-cli
else
    cat >&2 <<'MSG'
error: the Hugging Face CLI is not installed. Install it with one of:

  brew install hf
  pip install -U "huggingface_hub[cli]"

then run this script again.
MSG
    exit 1
fi

echo "Downloading unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL, about 36 GB)..."
"$HF" download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*"

if [ "$1" != "--no-draft" ]; then
    echo "Downloading RadixArk/Qwen4-35B-A3B-Dflash2 (about 1.5 GB)..."
    "$HF" download RadixArk/Qwen4-35B-A3B-Dflash2
fi

echo "Done. Try: mynf --chat -p \"Hello\" -n 64"
