#!/bin/bash
# Full retraining on the halo:hopper-1.3.1 image with 8 GPUs. Uploads the final model to $OUT_REPO if set (needs HF_TOKEN).
set -euo pipefail
cd /tmp
python3 -c "import urllib.request; urllib.request.urlretrieve('https://github.com/ParamDave5/halo/archive/refs/heads/competition.tar.gz', 'halo.tgz')"
tar xzf halo.tgz && cd halo-competition
python3 -m pip install -q -r experiments/requirements.txt || uv pip install --system -r experiments/requirements.txt
python3 experiments/retrain.py --out /tmp/runs
if [ -n "${OUT_REPO:-}" ]; then
  python3 -c "
import os
from huggingface_hub import HfApi
a = HfApi(); r = os.environ['OUT_REPO']
a.create_repo(r, private=True, exist_ok=True)
a.upload_folder(repo_id=r, folder_path='/tmp/runs/final_model', ignore_patterns=['merge_done.json'])
"
fi
