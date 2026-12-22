#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_DIR"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'Run on the rented Linux x86_64 server.' >&2
  exit 1
fi
if [[ "$(git branch --show-current)" != A ]]; then
  echo 'Expected branch A.' >&2
  exit 1
fi
mkdir -p paper/local paper/data results/A/logs
check_free_disk() {
  python3 - "$PROJECT_DIR/paper" "$1" <<'PY'
import shutil
import sys
free = shutil.disk_usage(sys.argv[1]).free / 2**30
minimum = int(sys.argv[2])
print(f'Available project disk: {free:.1f} GiB; required: {minimum} GiB')
if free < minimum:
    raise SystemExit('Insufficient free disk for the priority experiments.')
PY
}
check_free_disk 25
echo "Bootstrap started: $(date -Iseconds)"
PYTHON_BIN="${A_PYTHON_BIN:-python3.10}"
A_PYTHON_BIN="$PYTHON_BIN" bash "$SCRIPT_DIR/setup_blackwell.sh"
source paper/local/a-blackwell-env/bin/activate

PUBLIC_DATASETS=(churn california house adult diamond otto higgs-small)
NEED_DATA=0
for DATASET in "${PUBLIC_DATASETS[@]}"; do
  for PART in train val test; do
    [[ -f "paper/data/$DATASET/Y_$PART.npy" ]] || NEED_DATA=1
  done
done
if [[ "$NEED_DATA" == 1 ]]; then
  echo 'Downloading public data directly onto the server.'
  python "$SCRIPT_DIR/download_a_data.py" --mirror-first
fi

AVAILABLE=("${PUBLIC_DATASETS[@]}")
for DATASET in sberbank-housing ecom-offers; do
  if [[ -f "paper/data/$DATASET/Y_train.npy" && -f "paper/data/$DATASET/Y_val.npy" && -f "paper/data/$DATASET/Y_test.npy" ]]; then
    AVAILABLE+=("$DATASET")
  else
    echo "Pending group-provided TabReD data: $DATASET"
  fi
done
printf '%s\n' "${AVAILABLE[@]}" > results/A/logs/bootstrap_datasets.txt
check_free_disk 10
python results/A/scripts/prepare_a.py check --phase priority --datasets "${AVAILABLE[@]}" --gpu
python results/A/scripts/run_a.py --phase priority --datasets california --seeds 1 --workers 1
echo "Starting priority experiments: $(date -Iseconds)"
python results/A/scripts/run_a.py --phase priority --datasets "${AVAILABLE[@]}" --workers 2
echo "Priority experiments completed: $(date -Iseconds)"
