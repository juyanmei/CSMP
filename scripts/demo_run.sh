#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$ROOT_DIR/demo_data"
OUT_DIR="$ROOT_DIR/outputs/demo_run"

mkdir -p "$OUT_DIR"

echo "Running SMHI Top100 BN demo"
echo "  ROOT_DIR: $ROOT_DIR"
echo "  DATA_DIR: $DATA_DIR"
echo "  OUT_DIR : $OUT_DIR"

python -m smhi.train \
  --prof_path "$DATA_DIR/train_profile_filter.csv" \
  --meta_path "$DATA_DIR/train_metadata_filter.csv" \
  --output_dir "$OUT_DIR" \
  --target "Top100_BN_demo" \
  --n_folds 3 \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 16 \
  --learning_rate 0.0005 \
  --weight_decay 0.000001 \
  --min_abundance 0.0001 \
  --min_prevalence 0.1 \
  --top_species 100 \
  --balance_samples True \
  --sortFeature abundance \
  --use_mask \
  --model_type bn_enhanced \
  --dropout 0.1 \
  --bn_momentum 0.5 \
  --bn_eps 1e-8

python -m smhi.external_eval \
  --prof_path "$DATA_DIR/external_profile_filter.csv" \
  --meta_path "$DATA_DIR/external_metadata_filter.csv" \
  --model_dir "$OUT_DIR/Top100_BN_demo/model" \
  --feature_list "$OUT_DIR/Top100_BN_demo/model/profile_filtered.csv" \
  --batch_size 16 \
  --target "External_demo" \
  --n_folds 3 \
  --output_dir "$OUT_DIR/Top100_BN_demo/result/External_demo" \
  --train_results "$OUT_DIR/Top100_BN_demo/model/Val_predictions_all.csv" \
  --calibration_method percentile_mapping \
  --use_mask

echo "Done. Outputs:"
echo "  $OUT_DIR/Top100_BN_demo/"

