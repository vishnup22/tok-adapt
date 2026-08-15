#!/usr/bin/env bash
# Preflight gate: run this FIRST, before anything else in cluster_run/.
#
# 1. Confirms the environment (GPUs, CUDA, package versions) matches what
#    the rest of the run assumes -- catches driver/package drift before it
#    burns GPU-hours on stage 2+.
# 2. Runs the full pytest suite on THIS environment, not just CI's -- CI
#    is CPU-only (see the "TRL defaults bf16=True" commit in this repo's
#    history), so this is the first time the training-stage tests
#    actually exercise a CUDA path.
# 3. Captures reproducibility artifacts (git SHA, pip freeze, GPU info)
#    into cluster_run/artifacts/ so the run can be audited/reproduced
#    later -- 07_verify.py's report links back to these.
#
# Usage: bash cluster_run/00_preflight.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
ARTIFACTS="cluster_run/artifacts"
mkdir -p "$ARTIFACTS"

echo "== 1/5: environment fingerprint =="
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_sha: $(git rev-parse HEAD)"
  echo "git_branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "git_dirty: $(git diff --quiet && echo false || echo true)"
  echo "python: $(python --version 2>&1)"
} | tee "$ARTIFACTS/environment.txt"

echo "== 2/5: GPU check =="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "FATAL: nvidia-smi not found -- no NVIDIA driver visible." >&2
  exit 1
fi
nvidia-smi -L | tee "$ARTIFACTS/gpu_list.txt"
GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ "$GPU_COUNT" -lt 4 ]; then
  echo "FATAL: expected 4 GPUs, nvidia-smi reports $GPU_COUNT." >&2
  exit 1
fi
python -c "
import torch
assert torch.cuda.is_available(), 'torch does not see any CUDA device'
assert torch.cuda.device_count() >= 4, f'torch sees {torch.cuda.device_count()} GPUs, need 4'
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  cuda:{i} {props.name} {props.total_memory / 1e9:.1f}GB')
print(f'torch {torch.__version__}, CUDA {torch.version.cuda}, bf16 supported: {torch.cuda.is_bf16_supported()}')
" | tee "$ARTIFACTS/torch_cuda_info.txt"

echo "== 3/5: HF auth check (needed for gated Llama-3.2-1B + flores_plus) =="
python -c "
from huggingface_hub import whoami
try:
    info = whoami()
    print(f'Authenticated as: {info[\"name\"]}')
except Exception as exc:
    raise SystemExit(
        'FATAL: not authenticated to Hugging Face. Set HF_TOKEN or run '
        '`huggingface-cli login`. Also confirm this account has accepted '
        'the license for meta-llama/Llama-3.2-1B and been granted access '
        'to openlanguagedata/flores_plus (both gated).\n'
        f'Underlying error: {exc}'
    )
"

echo "== 4/5: reproducibility artifacts =="
pip freeze > "$ARTIFACTS/pip_freeze.txt"
cp cluster_run/pipeline.yaml cluster_run/accelerate_config.yaml "$ARTIFACTS/"
echo "Captured pip_freeze.txt, pipeline.yaml, accelerate_config.yaml -> $ARTIFACTS/"

echo "== 5/5: full pytest suite (this environment, not CI's) =="
pytest tests/ -v --color=yes | tee "$ARTIFACTS/pytest_output.txt"

echo ""
echo "Preflight passed. Artifacts in $ARTIFACTS/. Proceed to 01_fetch_wikipedia.py."
