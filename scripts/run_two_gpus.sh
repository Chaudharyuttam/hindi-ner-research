#!/usr/bin/env bash
# The reported run: every stage, with independent training jobs side by side on two GPUs.
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cfg() { python -c "from src.utils.common import load_config; c = load_config(); print($1)"; }
one() { python -c "import sys; from scripts.pipeline import *; a, n, s, t = sys.argv[1:]; n, s = int(n), int(s); c = load_config(); train_and_select(c, a, n, s); t == 'test' and test_outputs(c, run_name(a, n, s))" "$@"; }
show() { grep --line-buffered -vE "HTTP Request|it/s|s/it|^$" | sed -u "s/^/[$1] /"; }
SEED=$(cfg "c['seed']"); SEED2=$(cfg "c['training']['second_seed']")
read -r SMALL MEDIUM LARGE <<< "$(cfg "*c['training']['sizes']")"
python -m scripts.prepare_data
# Round 1: candidate models and the two smaller sizes; baseline and the largest size
( export CUDA_VISIBLE_DEVICES=0; python -m scripts.pipeline models && one clean "$SMALL" "$SEED" no && one clean "$MEDIUM" "$SEED" no ) 2>&1 | show GPU0 &
( export CUDA_VISIBLE_DEVICES=1; python -m scripts.pipeline baseline && one clean "$LARGE" "$SEED" no ) 2>&1 | show GPU1 &
wait
for stage in models baseline size; do python -m scripts.pipeline $stage 2>&1 | show MAIN; done   # retries failures
SIZE=$(python -c "from scripts.pipeline import final_size; print(final_size())")
# Round 2: ablation on unfiltered data; second seed
( export CUDA_VISIBLE_DEVICES=0; one raw "$SIZE" "$SEED" test ) 2>&1 | show GPU0 &
( export CUDA_VISIBLE_DEVICES=1; one clean "$SIZE" "$SEED2" test ) 2>&1 | show GPU1 &
wait
python -m scripts.pipeline evaluate 2>&1 | show MAIN
python -m scripts.build_report
