#!/bin/bash
# Base and submitted model on the eval set, one vLLM server each. Run on the halo:vllm-0.34.0rc1.dev1133 image, 1 GPU.
set -euo pipefail
python3 -c "import pyarrow" 2>/dev/null || python3 -m pip install -q pyarrow || uv pip install --system pyarrow
get() { python3 -c "import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$1" "$2"; }
get https://raw.githubusercontent.com/ParamDave5/halo/competition/competition/eval.py /tmp/eval.py
export VLLM_SERVER_URL=http://localhost:8000
SEED=${SEED:-0}

run() {  # name, then the vllm model arguments
  local name=$1; shift
  local start=$SECONDS
  vllm serve "$@" --port 8000 --max-model-len 20480 --gpu-memory-utilization 0.90 --moe-backend triton \
    --limit-mm-per-prompt '{"image": 40}' > /tmp/$name.log 2>&1 &
  local pid=$!
  until python3 -c "import urllib.request; urllib.request.urlopen('$VLLM_SERVER_URL/v1/models', timeout=5)" 2>/dev/null; do
    kill -0 $pid 2>/dev/null || { tail -50 /tmp/$name.log; exit 1; }
    sleep 10
  done
  echo "$name server ready after $(( (SECONDS - start) / 60 )) min"
  echo "RESULT $name $(python3 /tmp/eval.py --seed $SEED --out /tmp/$name.json | tail -1)"
  echo "$name took $(( (SECONDS - start) / 60 )) min including server start"
  kill $pid; wait $pid || true
}

run ours sheriarty/inkling2-mini-robot-failure-diagnosis
run base thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
