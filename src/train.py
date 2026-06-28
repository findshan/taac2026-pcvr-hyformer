"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Log directory
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from utils import set_seed, EarlyStopping, create_logger
from dataset import FeatureSchema, get_pcvr_data, NUM_TIME_BUCKETS
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer


def parse_fid_csv(value: str) -> List[int]:
    if value is None:
        return []
    return [int(x.strip()) for x in str(value).split(',') if x.strip()]


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def build_feature_ablation_specs(pcvr_dataset: Any) -> List[Dict[str, Any]]:
    """Resolve the watchlist fids to tensor offsets/slots for validation ablation."""
    specs: List[Dict[str, Any]] = []
    masked_user_int_fids = set(getattr(pcvr_dataset, 'masked_user_int_fids', []) or [])
    masked_item_int_fids = set(getattr(pcvr_dataset, 'masked_item_int_fids', []) or [])
    masked_seq_fids = getattr(pcvr_dataset, 'masked_seq_fids', {}) or {}

    for fid in [51]:
        if fid in masked_user_int_fids:
            logging.info("Feature ablation skip already-masked user_int:%s", fid)
            continue
        try:
            offset, length = pcvr_dataset.user_int_schema.get_offset_length(fid)
        except KeyError:
            logging.warning("Feature ablation watchlist missing user_int:%s", fid)
            continue
        specs.append({
            "name": f"user_int:{fid}",
            "kind": "user_int",
            "fid": fid,
            "offset": int(offset),
            "length": int(length),
        })

    for fid in [11, 83, 84, 85]:
        if fid in masked_item_int_fids:
            logging.info("Feature ablation skip already-masked item_int:%s", fid)
            continue
        try:
            offset, length = pcvr_dataset.item_int_schema.get_offset_length(fid)
        except KeyError:
            logging.warning("Feature ablation watchlist missing item_int:%s", fid)
            continue
        specs.append({
            "name": f"item_int:{fid}",
            "kind": "item_int",
            "fid": fid,
            "offset": int(offset),
            "length": int(length),
        })

    seq_watch = {
        "seq_a": [38, 45],
        "seq_b": [74, 76],
        "seq_c": [47],
        "seq_d": [22],
    }
    for domain, fids in seq_watch.items():
        sideinfo_fids = list(getattr(pcvr_dataset, 'sideinfo_fids', {}).get(domain, []))
        domain_masked_fids = set(masked_seq_fids.get(domain, []) or [])
        for fid in fids:
            if fid in domain_masked_fids:
                logging.info("Feature ablation skip already-masked %s:%s", domain, fid)
                continue
            if fid not in sideinfo_fids:
                logging.warning("Feature ablation watchlist missing %s:%s", domain, fid)
                continue
            specs.append({
                "name": f"{domain}:{fid}",
                "kind": "seq",
                "domain": domain,
                "fid": fid,
                "slot": int(sideinfo_fids.index(fid)),
            })

    specs.append({
        "name": "watchlist_all",
        "kind": "group",
        "members": [dict(spec) for spec in specs],
    })
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--seed', type=int, default=2018,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')
    parser.add_argument('--use_bf16', action='store_true', default=False,
                        help='Enable bf16 autocast mixed precision on CUDA')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--prefetch_factor', type=int, default=4,
                        help='Number of batches prefetched per DataLoader worker '
                             '(effective only when --num_workers > 0)')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of training Row Groups to use (takes the first N%%)')
    parser.add_argument('--valid_ratio', type=float, default=0.01,
                        help='Fraction of all Row Groups used for validation (takes the tail)')
    parser.add_argument('--split_strategy', type=str, default='strict_row_time',
                        choices=['strict_row_time', 'rg_order'],
                        help='Validation split strategy. strict_row_time matches '
                             'lyf_taac: newest rows globally by timestamp. '
                             'rg_order keeps the legacy row-group tail split.')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')
    parser.add_argument('--use_time_sincos', action='store_true', default=False,
                        help='Append sample-level cyclic features '
                             '(hour_sin, hour_cos, dow_sin, dow_cos) to user_dense')
    parser.add_argument('--no_time_sincos', dest='use_time_sincos', action='store_false',
                        help='Disable sample-level cyclic time features')
    parser.add_argument('--time_jitter_sec', type=int, default=0,
                        help='Training-only random jitter (seconds) applied to sample '
                             'timestamp before computing time_sincos; 0 disables')
    parser.add_argument('--use_dense_norm', action='store_true', default=False,
                        help='Enable z-score normalization for user_dense features '
                             '(stats are computed on train split only)')
    parser.add_argument('--dense_norm_eps', type=float, default=1e-6,
                        help='Minimum std threshold for dense normalization')
    parser.add_argument('--feature_analysis', action='store_true', default=True,
                        help='Run watchlist/id feature diagnostics before training')
    parser.add_argument('--no_feature_analysis', dest='feature_analysis',
                        action='store_false',
                        help='Disable pre-training feature diagnostics')
    parser.add_argument('--feature_analysis_candidate_mode', type=str,
                        default='watch_plus_ids',
                        choices=['watch_plus_ids', 'watch_only', 'all_sparse'],
                        help='Feature analysis scope')
    parser.add_argument('--feature_analysis_id_vocab_threshold', type=int,
                        default=100000,
                        help='Auto-analyze sparse fids with vocab >= this threshold')
    parser.add_argument('--feature_analysis_max_train_rows', type=int,
                        default=50000,
                        help='Max train rows scanned by pre-training analysis')
    parser.add_argument('--feature_analysis_max_valid_rows', type=int,
                        default=30000,
                        help='Max valid rows scanned by pre-training analysis')
    parser.add_argument('--feature_analysis_match_max_rows', type=int,
                        default=30000,
                        help='Max valid rows scanned by seq_c:47/item match analysis')
    parser.add_argument('--feature_analysis_sample_strategy', type=str,
                        default='balanced',
                        choices=['balanced', 'head', 'tail', 'full'],
                        help='How pre-training feature analysis samples row groups')
    parser.add_argument('--feature_analysis_view_rows', type=int,
                        default=8000,
                        help='Rows per head/middle/tail feature-analysis view; '
                             '0 disables view diagnostics')
    parser.add_argument('--feature_analysis_time_budget_sec', type=float,
                        default=480.0,
                        help='Soft wall-clock budget for pre-training analysis; '
                             '0 disables the budget')
    parser.add_argument('--feature_analysis_log_top_k', type=int, default=30,
                        help='Number of high-risk feature rows printed to train.log')
    parser.add_argument('--feature_ablation_max_batches', type=int, default=20,
                        help='Validation batches for per-epoch watchlist zero-out ablation; 0 disables')
    parser.add_argument('--mask_negative_watchlist_features', action='store_true',
                        default=True,
                        help='Zero confirmed weak/negative screened fids '
                             'while preserving schema dimensions')
    parser.add_argument('--no_mask_negative_watchlist_features',
                        dest='mask_negative_watchlist_features',
                        action='store_false',
                        help='Disable the default reversible watchlist feature mask')
    parser.add_argument('--mask_user_int_fids', type=str, default='',
                        help='Comma-separated user_int fids to zero when feature mask is enabled')
    parser.add_argument('--mask_item_int_fids', type=str, default='83,84',
                        help='Comma-separated item_int fids to zero when feature mask is enabled')
    parser.add_argument('--mask_seq_fids', type=str,
                        default='',
                        help='Sequence fids to zero, format: seq_a:38,45;seq_b:74')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'focal'],
                        help='Loss type: bce = BCEWithLogits, focal = Focal Loss')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting)')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end (0 = never reset any Embedding)')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')
    parser.add_argument('--use_typed_aligned_pool', action='store_true', default=False,
                        help='Use typed dense/int aligned pooling for shared user fids')
    parser.add_argument('--aligned_pool_temperature_init', type=float, default=5.0,
                        help='Initial softmax temperature for quantile aligned pooling')
    parser.add_argument('--aligned_stat_fids', type=str, default='62,63,64,65,66',
                        help='Shared dense/int fids pooled by uniform mean')
    parser.add_argument('--aligned_quantile_fids', type=str, default='89,90,91',
                        help='Shared dense/int fids pooled by learnable softmax weights')
    parser.add_argument('--use_user_time_embedding', action='store_true', default=False,
                        help='Add sample timestamp hour/day/week embeddings to user NS tokens')
    parser.add_argument('--user_time_tz_offset_hours', type=int, default=8,
                        help='Timezone offset for user-side timestamp embeddings')

    args = parser.parse_args()

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')

    return args


def main() -> None:
    args = parse_args()

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed)
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f"Args: {vars(args)}")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    if args.feature_analysis:
        try:
            from feature_data_analysis import run_feature_analysis
            feature_analysis_dir = os.path.join(args.log_dir, 'feature_analysis')
            logging.info(
                "===== BEGIN_BASELINE6_DATAANALYSIS_PRETRAIN_FEATURE_SCAN =====")
            logging.info(
                "Pre-training feature analysis is synchronous: model/data-loader "
                "training setup starts only after END_BASELINE6_DATAANALYSIS_PRETRAIN_FEATURE_SCAN. "
                "Use --no_feature_analysis to skip it for a normal training run."
            )
            if writer:
                writer.add_scalar('FeatureAnalysis/pretrain_scan_state', 1, 0)
                writer.flush()
            analysis = run_feature_analysis(
                data_dir=args.data_dir,
                schema_path=schema_path,
                output_dir=feature_analysis_dir,
                valid_ratio=args.valid_ratio,
                train_ratio=args.train_ratio,
                split_strategy=args.split_strategy,
                candidate_mode=args.feature_analysis_candidate_mode,
                id_vocab_threshold=args.feature_analysis_id_vocab_threshold,
                max_train_rows=args.feature_analysis_max_train_rows,
                max_valid_rows=args.feature_analysis_max_valid_rows,
                match_max_rows=args.feature_analysis_match_max_rows,
                sample_strategy=args.feature_analysis_sample_strategy,
                view_rows=args.feature_analysis_view_rows,
                time_budget_sec=args.feature_analysis_time_budget_sec,
                log_top_k=args.feature_analysis_log_top_k,
            )
            logging.info(
                "BASELINE6_DATAANALYSIS_PRETRAIN_FEATURE_SCAN_META %s",
                json.dumps({
                    "output_dir": analysis["output_dir"],
                    "num_features": len(analysis["summaries"]),
                    "num_seqc47_match_rows": len(analysis["match_report"]),
                    "elapsed_sec": analysis["meta"].get("elapsed_sec"),
                    "time_budget_sec": analysis["meta"].get("time_budget_sec"),
                    "train_sample_rows": analysis["meta"].get("train_sample_rows"),
                    "valid_sample_rows": analysis["meta"].get("valid_sample_rows"),
                    "match_sample_rows_limit": analysis["meta"].get("match_sample_rows_limit"),
                    "train_scan_stopped_by_budget": analysis["meta"].get(
                        "train_scan_stopped_by_budget"),
                    "valid_scan_stopped_by_budget": analysis["meta"].get(
                        "valid_scan_stopped_by_budget"),
                    "sample_strategy": analysis["meta"].get("sample_strategy"),
                    "view_rows": analysis["meta"].get("view_rows"),
                    "top_actions": [
                        {
                            "feature": row["feature"],
                            "action": row["suggested_action"],
                            "risk": row["memorization_risk"],
                            "valid_te_auc": row["valid_te_auc"],
                            "valid_value_unseen_rate": row["valid_value_unseen_rate"],
                        }
                        for row in analysis["summaries"][:10]
                    ],
                }, ensure_ascii=False),
            )
            logging.info(
                "===== END_BASELINE6_DATAANALYSIS_PRETRAIN_FEATURE_SCAN =====")
            if writer:
                writer.add_scalar('FeatureAnalysis/pretrain_scan_state', 2, 0)
                writer.flush()
        except Exception as exc:  # noqa: BLE001
            logging.exception(
                "Pre-training feature analysis failed, continuing training: %s",
                exc,
            )
            if writer:
                writer.add_scalar('FeatureAnalysis/pretrain_scan_state', -1, 0)
                writer.flush()
    else:
        logging.info("Pre-training feature analysis disabled by --no_feature_analysis")

    # Parse per-domain sequence-length overrides.
    seq_max_lens = {}
    if args.seq_max_lens:
        for pair in args.seq_max_lens.split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    logging.info("Feature-analysis phase finished; building Parquet data loaders")
    logging.info("Using Parquet data format (IterableDataset)")
    masked_user_int_fids = args.mask_user_int_fids if args.mask_negative_watchlist_features else ''
    masked_item_int_fids = args.mask_item_int_fids if args.mask_negative_watchlist_features else ''
    masked_seq_fids = args.mask_seq_fids if args.mask_negative_watchlist_features else ''
    logging.info(
        "Reversible negative feature mask: enabled=%s user_int=%s item_int=%s seq=%s",
        args.mask_negative_watchlist_features,
        masked_user_int_fids,
        masked_item_int_fids,
        masked_seq_fids,
    )
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
        split_strategy=args.split_strategy,
        use_time_sincos=args.use_time_sincos,
        time_jitter_sec=args.time_jitter_sec,
        use_dense_norm=args.use_dense_norm,
        dense_norm_eps=args.dense_norm_eps,
        masked_user_int_fids=masked_user_int_fids,
        masked_item_int_fids=masked_item_int_fids,
        masked_seq_fids=masked_seq_fids,
    )
    dense_norm_stats_path = None
    dense_norm_stats = getattr(pcvr_dataset, 'user_dense_norm_stats', None)
    if dense_norm_stats:
        dense_norm_stats_path = os.path.join(args.ckpt_dir, 'dense_norm_stats.json')
        with open(dense_norm_stats_path, 'w', encoding='utf-8') as f:
            json.dump(dense_norm_stats, f)
        logging.info(f"Saved dense normalization stats to {dense_norm_stats_path}")
    elif args.use_dense_norm:
        logging.warning("Dense normalization enabled, but no user_dense stats were produced")

    # ---- NS groups ----
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)
    user_int_fids = [int(fid) for fid, _, _ in pcvr_dataset.user_int_schema.entries]
    item_int_fids = [int(fid) for fid, _, _ in pcvr_dataset.item_int_schema.entries]
    user_dense_feature_specs = [
        (int(fid), int(offset), int(length))
        for fid, offset, length in pcvr_dataset.user_dense_schema.entries
    ]
    aligned_stat_fids = parse_fid_csv(args.aligned_stat_fids)
    aligned_quantile_fids = parse_fid_csv(args.aligned_quantile_fids)
    args.aligned_stat_fids = aligned_stat_fids
    args.aligned_quantile_fids = aligned_quantile_fids

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_int_fids": user_int_fids,
        "item_int_fids": item_int_fids,
        "user_dense_feature_specs": user_dense_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": NUM_TIME_BUCKETS if args.use_time_buckets else 0,
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "emb_skip_threshold": args.emb_skip_threshold,
        "seq_id_threshold": args.seq_id_threshold,
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
        "use_typed_aligned_pool": args.use_typed_aligned_pool,
        "aligned_pool_temperature_init": args.aligned_pool_temperature_init,
        "aligned_stat_fids": aligned_stat_fids,
        "aligned_quantile_fids": aligned_quantile_fids,
        "use_user_time_embedding": args.use_user_time_embedding,
        "user_time_tz_offset_hours": args.user_time_tz_offset_hours,
    }

    model = PCVRHyFormer(**model_args).to(args.device)

    # Log model sizing info.
    num_sequences = len(pcvr_dataset.seq_domains)
    num_ns = model.num_ns
    T = args.num_queries * num_sequences + num_ns
    logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    feature_ablation_specs = build_feature_ablation_specs(pcvr_dataset)
    if args.feature_ablation_max_batches > 0:
        logging.info(
            "Feature ablation enabled: max_batches=%s specs=%s",
            args.feature_ablation_max_batches,
            feature_ablation_specs,
        )

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        sparse_lr=args.sparse_lr,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        dense_norm_stats_path=dense_norm_stats_path,
        eval_every_n_steps=args.eval_every_n_steps,
        train_config=vars(args),
        use_bf16=args.use_bf16,
        feature_ablation_specs=feature_ablation_specs,
        feature_ablation_max_batches=args.feature_ablation_max_batches,
    )

    logging.info("Starting trainer.train()")
    trainer.train()
    writer.close()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
