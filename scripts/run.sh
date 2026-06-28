#!/bin/bash
# PCVRHyFormer training launcher.
#
# Set the following env vars before invoking, or override with CLI flags:
#   TRAIN_DATA_PATH   Parquet directory (must contain schema.json)
#   TRAIN_CKPT_PATH   Checkpoint output directory
#   TRAIN_LOG_PATH    Log file directory
#   TRAIN_TF_EVENTS_PATH  (optional) TensorBoard events directory
#
# Example:
#   TRAIN_DATA_PATH=/data/taac2026 \
#   TRAIN_CKPT_PATH=./ckpts \
#   TRAIN_LOG_PATH=./logs \
#   bash scripts/run.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -u "${REPO_ROOT}/src/train.py" \
    --batch_size 256 \
    --lr 1e-4 \
    --num_epochs 15 \
    --patience 3 \
    --seed 99 \
    --num_workers 8 \
    --prefetch_factor 4 \
    --buffer_batches 20 \
    --valid_ratio 0.04 \
    --split_strategy rg_order \
    --eval_every_n_steps 0 \
    --seq_max_lens "seq_a:256,seq_b:256,seq_c:512,seq_d:512" \
    --use_time_sincos \
    --time_jitter_sec 7200 \
    --use_dense_norm \
    --dense_norm_eps 1e-6 \
    --mask_negative_watchlist_features \
    --mask_item_int_fids "83,84" \
    --d_model 64 \
    --emb_dim 64 \
    --num_queries 2 \
    --num_hyformer_blocks 2 \
    --num_heads 4 \
    --dropout_rate 0.04 \
    --loss_type bce \
    --sparse_lr 0.05 \
    --emb_skip_threshold 1000000 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --use_typed_aligned_pool \
    --aligned_pool_temperature_init 5.0 \
    --aligned_stat_fids "62,63,64,65,66" \
    --aligned_quantile_fids "89,90,91" \
    --ns_groups_json "${REPO_ROOT}/src/ns_groups.json" \
    --use_bf16 \
    "$@"
