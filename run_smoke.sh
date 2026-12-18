#!/usr/bin/env bash
# Full pipeline on synthetic data, CPU, a few minutes. Never touches results/ or work/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-$(mktemp -d)}"
python -m tests.smoke_fixture "$OUT"
export NAAMAPADAM_ZIP="$OUT/naamapadam_synthetic.zip" HINDI_NER_CONFIG="$OUT/config.yaml"
export HINDI_NER_WORK="$OUT/work" HINDI_NER_RESULTS="$OUT/results" HINDI_NER_README="$OUT/README.md"
python -m scripts.prepare_data
python -m scripts.pipeline all
python -m scripts.build_report
echo "SMOKE OK: $OUT (synthetic data; the numbers are meaningless)"
