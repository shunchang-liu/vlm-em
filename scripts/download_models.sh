#!/bin/bash
# Download fine-tuned weights into models/<model>/<task>/ (or $MEM_MODELS).
# The model repository is gated: request access on its Hugging Face page, then log in
# (`hf auth login` or HF_TOKEN) before running this. Each model lives on its own branch,
# <model>__<task>, of the repository.
#   bash scripts/download_models.sh                               # everything (105 GB)
#   bash scripts/download_models.sh qwen3vl-8b gemma3-4b          # all tasks of these models
#   bash scripts/download_models.sh qwen3vl-8b/careless_object    # one model and task
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
HF_REPO=${MEM_HF_MODELS:-Shunchang/multimodal-em-models}
python - "$HF_REPO" "${MEM_MODELS:-$REPO/models}" "$@" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo, dest, keys = sys.argv[1], Path(sys.argv[2]), [k.strip("/") for k in sys.argv[3:]]
branches = sorted(b.name for b in HfApi().list_repo_refs(repo).branches if "__" in b.name)
picked = [b for b in branches if not keys or any(b == k.replace("/", "__") or b.split("__")[0] == k for k in keys)]
missing = [k for k in keys if not any(b == k.replace("/", "__") or b.split("__")[0] == k for b in branches)]
if missing:
    sys.exit(f"not in {repo}: {', '.join(missing)}")
for b in picked:
    model, task = b.split("__")
    path = snapshot_download(repo_id=repo, revision=b, local_dir=dest / model / task,
                             ignore_patterns=["README.md", ".gitattributes"])
    print("weights ->", path)
PY
