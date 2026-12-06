#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo 'CUDA_VISIBLE_DEVICES must be a comma-separated list of GPU indices.' >&2; exit 1
fi
if (( ${#GPUS[@]} > 3 )); then echo 'Select at most three GPUs (three seeds).' >&2; exit 1; fi
for ((i=0;i<${#GPUS[@]};i++)); do
  for ((j=i+1;j<${#GPUS[@]};j++)); do
    if [[ "${GPUS[i]}" == "${GPUS[j]}" ]]; then echo 'Duplicate GPU index' >&2; exit 1; fi
  done
done
OUT=outputs/paper_sharing
mkdir -p "$OUT/logs" "$OUT/environment"
# Single orchestrator lock; prevents overlapping invocations in the same output.
exec 9>"$OUT/.run.lock"
if ! flock -n 9; then echo 'Another run is using this output directory.' >&2; exit 1; fi
python -c 'import sys; sys.path.insert(0,"paper_sharing"); from config import setup_output; setup_output()'
git rev-parse HEAD > "$OUT/environment/git_commit.txt"
git status --short > "$OUT/environment/git_status.txt"
git diff e9ec39a58805c3c44c650e2e745c0aa600824f0e -- hidiffusion > "$OUT/environment/upstream_core_diff.patch"
if [[ -s "$OUT/environment/upstream_core_diff.patch" ]]; then echo 'Upstream hidiffusion source has changes; review before running.'; exit 1; fi
python -m pip freeze > "$OUT/environment/environment_freeze.txt"
nvidia-smi > "$OUT/environment/nvidia_smi.txt"
# Fixed seed-to-GPU mapping for matched method comparisons, including resume.
python - "$CUDA_VISIBLE_DEVICES" <<'PYMAP'
import json, sys
from pathlib import Path
devices = sys.argv[1].split(',')
mapping = {str(seed): devices[i % len(devices)] for i, seed in enumerate([1,2,3])}
p = Path('outputs/paper_sharing/environment/seed_gpu_mapping.json')
if p.exists() and json.loads(p.read_text()) != mapping:
    raise SystemExit('GPU mapping changed. Resume with the same CUDA_VISIBLE_DEVICES or clear the output.')
p.write_text(json.dumps(mapping, indent=2)+'\n')
print('Seed-to-GPU mapping:', mapping)
PYMAP

# Each GPU has a dedicated worker; each seed runs all three methods on the
# same device. No model sharding, no concurrent writers to the same image.
run_worker() {
    local gpu="$1"; shift
    local method
    for method in baseline raunet hidiffusion; do
        CUDA_VISIBLE_DEVICES="$gpu" python -u paper_sharing/run_experiments.py \
            --method "$method" --seeds "$@" 2>&1 | tee -a "$OUT/logs/gpu_${gpu}_${method}.log" || return 1
    done
}
pids=()
for ((i=0;i<${#GPUS[@]};i++)); do
    seeds=()
    for ((j=i;j<3;j+=${#GPUS[@]})); do seeds+=("$((j+1))"); done
    run_worker "${GPUS[i]}" "${seeds[@]}" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
done
if (( failed )); then
    echo 'At least one worker failed. Check per-GPU logs; resume with the same command.' >&2
    exit 1
fi
# All workers have exited. CLIP runs once on the first selected GPU.
CUDA_VISIBLE_DEVICES="${GPUS[0]}" python -u paper_sharing/evaluate_clip.py --device "${CLIP_DEVICE:-cuda}" 2>&1 | tee -a "$OUT/logs/clip.log"
python paper_sharing/summarize_results.py | tee "$OUT/logs/summary.log"
python paper_sharing/visualize_results.py grids
bash paper_sharing/export_results.sh
