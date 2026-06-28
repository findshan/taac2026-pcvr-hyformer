"""PCVR Parquet dataset module (performance-tuned).

Reads raw multi-column Parquet directly and obtains feature metadata from
``schema.json``.

Optimizations:
- Pre-allocated numpy buffers to eliminate ``np.zeros`` + ``np.stack`` overhead.
- Fused padding loop over sequence domains that writes directly into a 3D buffer.
- Pre-computed column-index lookup to avoid per-row string lookups.
- ``file_system`` tensor-sharing strategy to work around ``/dev/shm`` exhaustion
  when using many DataLoader workers.
"""

import os
import logging
import random
import json
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.multiprocessing
from torch.utils.data import IterableDataset, DataLoader
from typing import Any, Dict, Iterator, List, Optional, Tuple

# numpy.typing is available since numpy >= 1.20; on older numpy fall back to a
# no-op shim so that forward-referenced annotations like ``npt.NDArray[np.int64]``
# keep working as plain strings without raising at import time.
try:
    import numpy.typing as npt  # noqa: F401
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


# ─────────────────────────── Feature Schema ──────────────────────────────────


class FeatureSchema:
    """Records ``(feature_id, offset, length)`` for each feature so downstream
    code can locate the segment of the flattened tensor that belongs to a
    specific feature id.

    For int features:
      - int_value: length = 1
      - int_array: length = array length
      - int_array_and_float_array: int part length
    For dense features:
      - float_value: length = 1
      - float_array: length = array length
      - int_array_and_float_array: float part length
    """

    def __init__(self) -> None:
        # Ordered list of (feature_id, offset, length).
        self.entries: List[Tuple[int, int, int]] = []
        self.total_dim: int = 0
        # Quick lookup from fid to its (offset, length).
        self._fid_to_entry: Dict[int, Tuple[int, int]] = {}

    def add(self, feature_id: int, length: int) -> None:
        """Append a feature to the schema."""
        offset = self.total_dim
        self.entries.append((feature_id, offset, length))
        self._fid_to_entry[feature_id] = (offset, length)
        self.total_dim += length

    def get_offset_length(self, feature_id: int) -> Tuple[int, int]:
        """Get ``(offset, length)`` for a feature_id."""
        return self._fid_to_entry[feature_id]

    @property
    def feature_ids(self) -> List[int]:
        """Return all feature_ids in their insertion order."""
        return [fid for fid, _, _ in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSON dumping)."""
        return {
            'entries': self.entries,
            'total_dim': self.total_dim,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FeatureSchema':
        """Reconstruct a :class:`FeatureSchema` from its dict form."""
        schema = cls()
        for fid, offset, length in d['entries']:
            schema.entries.append((fid, offset, length))
            schema._fid_to_entry[fid] = (offset, length)
        schema.total_dim = d['total_dim']
        return schema

    def __repr__(self) -> str:
        lines = [f"FeatureSchema(total_dim={self.total_dim}, features=["]
        for fid, offset, length in self.entries:
            lines.append(f"  fid={fid}: offset={offset}, length={length}")
        lines.append("])")
        return "\n".join(lines)


def _normalize_fid_list(value: Optional[Any]) -> List[int]:
    """Parse ``1,2,3`` or an iterable into a de-duplicated fid list."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        raw_parts = value.replace(';', ',').split(',')
    elif isinstance(value, (list, tuple, set)):
        raw_parts = list(value)
    else:
        raw_parts = [value]

    out: List[int] = []
    seen = set()
    for part in raw_parts:
        text = str(part).strip()
        if not text:
            continue
        fid = int(text)
        if fid not in seen:
            out.append(fid)
            seen.add(fid)
    return out


def _normalize_seq_fids(value: Optional[Any]) -> Dict[str, List[int]]:
    """Parse ``seq_a:1,2;seq_b:3`` or a dict into ``{domain: [fid, ...]}``."""
    if value is None:
        return {}
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        out: Dict[str, List[int]] = {}
        for segment in value.split(';'):
            segment = segment.strip()
            if not segment:
                continue
            if ':' not in segment:
                logging.warning("Ignoring malformed seq mask segment: %s", segment)
                continue
            domain, fids = segment.split(':', 1)
            domain = domain.strip()
            if domain:
                out[domain] = _normalize_fid_list(fids)
        return out
    if isinstance(value, dict):
        return {
            str(domain).strip(): _normalize_fid_list(fids)
            for domain, fids in value.items()
            if str(domain).strip()
        }
    raise TypeError(f"Unsupported seq fid mask spec: {type(value)!r}")

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

# Time-delta bucket boundaries (64 edges -> 65 buckets: 0=padding, 1..64).
BUCKET_BOUNDARIES = np.array([
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    120, 180, 240, 300, 360, 420, 480, 540, 600,
    900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600,
    5400, 7200, 9000, 10800, 12600, 14400, 16200, 18000, 19800, 21600,
    32400, 43200, 54000, 64800, 75600, 86400,
    172800, 259200, 345600, 432000, 518400, 604800,
    1123200, 1641600, 2160000, 2592000,
    4320000, 6048000, 7776000,
    11664000, 15552000,
    31536000,
], dtype=np.int64)

# Total number of time-bucket embedding slots (= number of boundaries + 1, with
# padding=0 included).
#
# This constant is uniquely determined by the length of BUCKET_BOUNDARIES; on
# the model side, ``nn.Embedding(num_embeddings=NUM_TIME_BUCKETS)`` must match
# this value exactly, otherwise an IndexError may be raised at runtime.
#
# That is why ``train.py`` / ``infer.py`` only expose the boolean flag
# ``--use_time_buckets`` and derive the concrete bucket count from here.
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1

def _pad_varlen_float_arrow_column(
    arrow_col: "pa.ListArray",
    max_dim: int,
    batch_size: int,
) -> "npt.NDArray[np.float32]":
    """Pad an Arrow ``ListArray<float>`` to shape ``[B, max_dim]``."""
    offsets = arrow_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    values = arrow_col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

    padded = np.zeros((batch_size, max_dim), dtype=np.float32)
    lengths = np.minimum(offsets[1:] - offsets[:-1], max_dim).astype(np.int64, copy=False)
    total = int(lengths.sum())
    if total > 0:
        rows = np.repeat(np.arange(batch_size, dtype=np.int64), lengths)
        starts = np.repeat(offsets[:-1], lengths)
        lens_cumsum = np.cumsum(lengths, dtype=np.int64)
        row_offsets = np.repeat(lens_cumsum - lengths, lengths)
        cols = np.arange(total, dtype=np.int64) - row_offsets
        src = starts + cols
        padded[rows, cols] = values[src]
    return padded


def compute_user_dense_stats(
    schema_path: str,
    rg_list: List[Tuple[str, int, int, Optional[np.ndarray]]],
    eps: float = 1e-6,
) -> Optional[Dict[str, List[float]]]:
    """Compute train-set mean/std for user-dense features from row groups."""
    if not rg_list:
        return None

    with open(schema_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    user_dense_cols: List[List[int]] = raw.get('user_dense', [])
    if not user_dense_cols:
        return None

    first_file = rg_list[0][0]
    first_pf = pq.ParquetFile(first_file)
    col_idx = {name: i for i, name in enumerate(first_pf.schema_arrow.names)}

    dense_plan = []
    dense_col_names = []
    total_dim = 0
    for fid, dim in user_dense_cols:
        col_name = f'user_dense_feats_{fid}'
        if col_idx.get(col_name) is None:
            raise KeyError(f"Missing dense column user_dense_feats_{fid} in parquet schema")
        dense_plan.append((col_name, dim, total_dim))
        dense_col_names.append(col_name)
        total_dim += dim

    sum_vec = np.zeros(total_dim, dtype=np.float64)
    sumsq_vec = np.zeros(total_dim, dtype=np.float64)
    total_rows = 0

    for entry in rg_list:
        file_path, rg_idx, _, row_indices = _normalize_row_group_entry(entry)
        pf = pq.ParquetFile(file_path)
        if row_indices is None:
            batch_iter = pf.iter_batches(
                batch_size=8192,
                row_groups=[rg_idx],
                columns=dense_col_names,
            )
        else:
            full_tbl = pf.read_row_group(rg_idx, columns=dense_col_names)
            filtered_tbl = full_tbl.take(pa.array(row_indices))
            batch_iter = filtered_tbl.to_batches(max_chunksize=8192)

        for batch in batch_iter:
            B = batch.num_rows
            dense = np.zeros((B, total_dim), dtype=np.float32)
            batch_col_idx = {name: i for i, name in enumerate(batch.schema.names)}
            for col_name, dim, offset in dense_plan:
                dense[:, offset:offset + dim] = _pad_varlen_float_arrow_column(
                    batch.column(batch_col_idx[col_name]), dim, B)
            dense64 = dense.astype(np.float64, copy=False)
            sum_vec += dense64.sum(axis=0)
            sumsq_vec += np.square(dense64).sum(axis=0)
            total_rows += B

    if total_rows <= 0:
        return None

    mean = sum_vec / float(total_rows)
    var = np.maximum(sumsq_vec / float(total_rows) - np.square(mean), 0.0)
    std = np.sqrt(var)
    # Constant/near-constant dims are kept as-is after centering.
    std = np.where(std < eps, 1.0, std)

    return {
        'mean': mean.astype(np.float32).tolist(),
        'std': std.astype(np.float32).tolist(),
    }


def _normalize_row_group_entry(
    entry: Tuple[Any, ...],
) -> Tuple[str, int, int, Optional[np.ndarray]]:
    """Return row-group entries as (file, rg_idx, n_rows, row_indices_or_None)."""
    if len(entry) == 4:
        file_path, rg_idx, n_rows, row_indices = entry
        return file_path, int(rg_idx), int(n_rows), row_indices
    if len(entry) == 3:
        file_path, rg_idx, n_rows = entry
        return file_path, int(rg_idx), int(n_rows), None
    raise ValueError(f"Unsupported row-group entry: {entry!r}")


def build_row_group_split(
    data_dir: str,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    split_strategy: str = 'strict_row_time',
) -> Tuple[
    List[Tuple[str, int, int, Optional[np.ndarray]]],
    List[Tuple[str, int, int, Optional[np.ndarray]]],
    Dict[str, Any],
]:
    """Build train/valid row-group lists using the lyf_taac strict time split.

    ``strict_row_time`` scans the sample-level ``timestamp`` column and masks
    rows inside each row group, so the validation side contains the newest rows
    globally rather than whichever rows happen to sit in the last parquet row
    groups. ``rg_order`` preserves the old baseline behavior for comparison.
    """
    import glob as _glob

    pq_files = sorted(_glob.glob(os.path.join(data_dir, '*.parquet')))
    if not pq_files:
        raise FileNotFoundError(f"No .parquet files in {data_dir}")
    if split_strategy not in ('strict_row_time', 'rg_order'):
        raise ValueError(
            f"Unsupported split_strategy={split_strategy}. "
            "Expected one of ['strict_row_time', 'rg_order']"
        )

    if split_strategy == 'rg_order':
        rg_info: List[Tuple[str, int, int, Optional[np.ndarray]]] = []
        for f in pq_files:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                rg_info.append((f, i, pf.metadata.row_group(i).num_rows, None))
        total_rgs = len(rg_info)
        n_valid_rgs = max(1, int(total_rgs * valid_ratio))
        n_train_rgs = total_rgs - n_valid_rgs
        if train_ratio < 1.0:
            n_train_rgs = max(1, int(n_train_rgs * train_ratio))
            logging.info(
                "rg_order split | train_ratio=%s: using %s train Row Groups",
                train_ratio,
                n_train_rgs,
            )
        train_rg_list = rg_info[:n_train_rgs]
        valid_rg_list = rg_info[n_train_rgs:]
        train_rows = sum(r[2] for r in train_rg_list)
        valid_rows = sum(r[2] for r in valid_rg_list)
        logging.info(
            "rg_order split: %s train (%s rows), %s valid (%s rows)",
            n_train_rgs,
            train_rows,
            n_valid_rgs,
            valid_rows,
        )
        return train_rg_list, valid_rg_list, {
            'split_strategy': split_strategy,
            'train_rows': train_rows,
            'valid_rows': valid_rows,
            'total_rgs': total_rgs,
        }

    rg_info: List[Tuple[str, int, int, np.ndarray]] = []
    n_with_ts = 0
    n_no_ts = 0
    for f in pq_files:
        pf = pq.ParquetFile(f)
        try:
            ts_col_idx = pf.schema_arrow.names.index('timestamp')
        except ValueError:
            ts_col_idx = -1
        for i in range(pf.metadata.num_row_groups):
            rg_meta = pf.metadata.row_group(i)
            num_rows = rg_meta.num_rows
            ts_arr: Optional[np.ndarray] = None
            if ts_col_idx >= 0 and num_rows > 0:
                try:
                    tbl = pf.read_row_group(i, columns=['timestamp'])
                    ts_arr = (
                        tbl.column('timestamp')
                        .to_numpy(zero_copy_only=False)
                        .astype(np.int64)
                    )
                    n_with_ts += 1
                except Exception as exc:  # noqa: BLE001
                    logging.warning(
                        "Failed to scan timestamp for %s rg=%s: %s; using synthetic order.",
                        os.path.basename(f),
                        i,
                        exc,
                    )
            if ts_arr is None:
                ts_arr = np.full(num_rows, len(rg_info), dtype=np.int64)
                n_no_ts += 1
            rg_info.append((f, i, num_rows, ts_arr))

    total_rgs = len(rg_info)
    total_rows = sum(r[2] for r in rg_info)
    if total_rows <= 0:
        raise ValueError(f"No rows found in parquet files under {data_dir}")
    logging.info(
        "Row-level ts scan: %s RGs scanned, %s RGs without ts "
        "(synthetic order) | total RGs=%s, total rows=%s",
        n_with_ts,
        n_no_ts,
        total_rgs,
        total_rows,
    )
    if n_no_ts == total_rgs:
        logging.warning(
            "No row group has a usable 'timestamp' column; row-level split "
            "degrades to file-glob order."
        )
    elif n_no_ts > 0:
        logging.warning(
            "%s/%s row groups have no timestamp; their positions use synthetic keys.",
            n_no_ts,
            total_rgs,
        )

    all_ts_sorted = np.sort(np.concatenate([r[3] for r in rg_info]))
    n_valid_rows = max(1, int(total_rows * valid_ratio))
    T_split = int(all_ts_sorted[total_rows - n_valid_rows])

    n_train_total = total_rows - n_valid_rows
    if train_ratio < 1.0:
        n_train_kept = max(1, int(n_train_total * train_ratio))
        if n_train_kept < n_train_total:
            T_train_min = int(all_ts_sorted[total_rows - n_valid_rows - n_train_kept])
        else:
            T_train_min = None
    else:
        T_train_min = None

    train_rg_list: List[Tuple[str, int, int, Optional[np.ndarray]]] = []
    valid_rg_list: List[Tuple[str, int, int, Optional[np.ndarray]]] = []
    train_rows = 0
    valid_rows = 0
    train_max_ts: Optional[int] = None
    valid_min_ts: Optional[int] = None
    for f, i, _n, ts in rg_info:
        valid_mask = ts >= T_split
        train_mask = ~valid_mask
        if T_train_min is not None:
            train_mask &= ts >= T_train_min
        if train_mask.any():
            idx = np.where(train_mask)[0].astype(np.int64)
            train_rg_list.append((f, i, len(idx), idx))
            train_rows += len(idx)
            cur_max = int(ts[train_mask].max())
            train_max_ts = cur_max if train_max_ts is None else max(train_max_ts, cur_max)
        if valid_mask.any():
            idx = np.where(valid_mask)[0].astype(np.int64)
            valid_rg_list.append((f, i, len(idx), idx))
            valid_rows += len(idx)
            cur_min = int(ts[valid_mask].min())
            valid_min_ts = cur_min if valid_min_ts is None else min(valid_min_ts, cur_min)

    if not train_rg_list or not valid_rg_list:
        raise ValueError(
            "Row-level split produced an empty side: "
            f"train={train_rows} rows, valid={valid_rows} rows"
        )

    gap = None
    if train_max_ts is not None and valid_min_ts is not None:
        gap = valid_min_ts - train_max_ts
        logging.info(
            "Row-level time split: train [%s rg slices, %s rows, max_ts=%s] | "
            "valid [%s rg slices, %s rows, min_ts=%s] (gap=%ss) | T_split=%s%s",
            len(train_rg_list),
            train_rows,
            train_max_ts,
            len(valid_rg_list),
            valid_rows,
            valid_min_ts,
            gap,
            T_split,
            f", T_train_min={T_train_min}" if T_train_min is not None else "",
        )
        if gap < 0:
            logging.error(
                "Negative gap (%ss) after row-level split; check timestamp quality.",
                gap,
            )

    return train_rg_list, valid_rg_list, {
        'split_strategy': split_strategy,
        'train_rows': train_rows,
        'valid_rows': valid_rows,
        'total_rows': total_rows,
        'total_rgs': total_rgs,
        'T_split': T_split,
        'T_train_min': T_train_min,
        'train_max_ts': train_max_ts,
        'valid_min_ts': valid_min_ts,
        'gap_seconds': gap,
    }


class PCVRParquetDataset(IterableDataset):
    """PCVR dataset that reads raw multi-column Parquet directly.

    - int features: scalar or list (multi-hot); values <= 0 are mapped to 0 (padding).
    - dense features: ``list<float>``, variable-length padded up to ``max_dim``.
    - sequence features: ``list<int64>``, grouped by domain; includes side-info
      columns and an optional timestamp column (used for time-bucketing).
    - label: mapped from ``label_type == 2``.
    """

    def __init__(
        self,
        parquet_path: str,
        schema_path: str,
        batch_size: int = 256,
        seq_max_lens: Optional[Dict[str, int]] = None,
        shuffle: bool = True,
        buffer_batches: int = 20,
        row_group_range: Optional[Tuple[int, int]] = None,
        clip_vocab: bool = True,
        is_training: bool = True,
        row_group_list: Optional[List[Tuple[str, int, int, Optional[np.ndarray]]]] = None,
        use_time_sincos: bool = False,
        time_jitter_sec: int = 0,
        user_dense_mean: Optional[List[float]] = None,
        user_dense_std: Optional[List[float]] = None,
        masked_user_int_fids: Optional[Any] = None,
        masked_item_int_fids: Optional[Any] = None,
        masked_seq_fids: Optional[Any] = None,
    ) -> None:
        """
        Args:
            parquet_path: either a directory containing ``*.parquet`` files or
                a single parquet file path.
            schema_path: path of the schema JSON describing feature layouts.
            batch_size: fixed batch size used for the pre-allocated buffers.
            seq_max_lens: optional per-domain override of sequence truncation,
                e.g. ``{'seq_d': 256}``. Domains not listed fall back to the
                schema default of 256.
            shuffle: whether to shuffle within a ``buffer_batches``-sized window.
            buffer_batches: shuffle buffer size in units of batches.
            row_group_range: ``(start, end)`` slice of Row Groups; ``None`` to
                use all Row Groups.
            clip_vocab: if True, clip out-of-bound ids to 0; if False, raise.
            is_training: if True, derive ``label`` from ``label_type == 2``;
                if False, return an all-zeros label column.
            row_group_list: optional explicit list of row groups/slices from
                ``build_row_group_split``. Entries are ``(file, rg, rows,
                row_indices_or_None)``.
            user_dense_mean/std: optional precomputed dense normalization stats.
            masked_*_fids: feature ids kept in the schema but zeroed at batch
                construction time. This makes risky-feature removal reversible.
        """
        super().__init__()

        # Accept either a directory or a single file path.
        if os.path.isdir(parquet_path):
            import glob
            files = sorted(glob.glob(os.path.join(parquet_path, '*.parquet')))
            if not files:
                raise FileNotFoundError(f"No .parquet files in {parquet_path}")
            self._parquet_files = files
        else:
            self._parquet_files = [parquet_path]

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buffer_batches = buffer_batches
        self.clip_vocab = clip_vocab
        self.is_training = is_training
        self.use_time_sincos = use_time_sincos
        self.time_jitter_sec = int(max(0, time_jitter_sec))
        # Out-of-bound statistics:
        #   {(group, col_idx): {'count': N, 'max': M, 'min_oob': M, 'vocab': V}}
        self._oob_stats: Dict[Tuple[str, int], Dict[str, int]] = {}

        # Build the list of Row Groups. `row_group_list` can contain row-level
        # masks from the strict timestamp split.
        if row_group_list is not None:
            self._rg_list = [_normalize_row_group_entry(entry) for entry in row_group_list]
        else:
            self._rg_list = []
            for f in self._parquet_files:
                pf = pq.ParquetFile(f)
                for i in range(pf.metadata.num_row_groups):
                    self._rg_list.append((f, i, pf.metadata.row_group(i).num_rows, None))

            if row_group_range is not None:
                start, end = row_group_range
                self._rg_list = self._rg_list[start:end]

        self.num_rows = sum(r[2] for r in self._rg_list)

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})

        self.masked_user_int_fids = _normalize_fid_list(masked_user_int_fids)
        self.masked_item_int_fids = _normalize_fid_list(masked_item_int_fids)
        self.masked_seq_fids = _normalize_seq_fids(masked_seq_fids)
        self._masked_user_int_slices = self._resolve_int_mask_slices(
            'user_int', self.user_int_schema, self.masked_user_int_fids)
        self._masked_item_int_slices = self._resolve_int_mask_slices(
            'item_int', self.item_int_schema, self.masked_item_int_fids)
        self._masked_seq_slots = self._resolve_seq_mask_slots(self.masked_seq_fids)
        self.feature_mask_summary = {
            'user_int': self.masked_user_int_fids,
            'item_int': self.masked_item_int_fids,
            'seq': self.masked_seq_fids,
            'resolved_user_int_slices': [
                {'fid': fid, 'offset': offset, 'length': length}
                for fid, offset, length in self._masked_user_int_slices
            ],
            'resolved_item_int_slices': [
                {'fid': fid, 'offset': offset, 'length': length}
                for fid, offset, length in self._masked_item_int_slices
            ],
            'resolved_seq_slots': {
                domain: [{'fid': fid, 'slot': slot} for fid, slot in slots]
                for domain, slots in self._masked_seq_slots.items()
            },
        }
        if (
            self._masked_user_int_slices
            or self._masked_item_int_slices
            or self._masked_seq_slots
        ):
            logging.info(
                "Feature masking enabled (schema preserved, values zeroed): %s",
                json.dumps(self.feature_mask_summary, sort_keys=True),
            )

        # Optional sample-level cyclic time features appended to user_dense.
        self._base_user_dense_dim = self.user_dense_schema.total_dim
        self._time_sincos_dim = 4 if self.use_time_sincos else 0
        self._time_sincos_offset = self._base_user_dense_dim
        if self._time_sincos_dim > 0:
            self.user_dense_schema.total_dim += self._time_sincos_dim

        # ---- Pre-compute column index lookup ----
        pf = pq.ParquetFile(self._parquet_files[0])
        schema_names = pf.schema_arrow.names
        self._col_idx = {name: i for i, name in enumerate(schema_names)}

        # ---- Pre-allocate numpy buffers ----
        B = batch_size
        self._buf_user_int = np.zeros((B, self.user_int_schema.total_dim), dtype=np.int64)
        self._buf_item_int = np.zeros((B, self.item_int_schema.total_dim), dtype=np.int64)
        self._buf_user_dense = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_time_sincos = np.zeros((B, 4), dtype=np.float32)
        self._buf_seq = {}
        self._buf_seq_tb = {}
        self._buf_seq_lens = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_lens[domain] = np.zeros(B, dtype=np.int64)

        # ---- Pre-compute (col_idx, offset, vocab_size) plans for int columns ----
        self._user_int_plan = []  # [(col_idx, dim, offset, vocab_size), ...]
        offset = 0
        for fid, vs, dim in self._user_int_cols:
            ci = self._col_idx.get(f'user_int_feats_{fid}')
            self._user_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._item_int_plan = []
        offset = 0
        for fid, vs, dim in self._item_int_cols:
            ci = self._col_idx.get(f'item_int_feats_{fid}')
            self._item_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._user_dense_plan = []
        offset = 0
        for fid, dim in self._user_dense_cols:
            ci = self._col_idx.get(f'user_dense_feats_{fid}')
            self._user_dense_plan.append((ci, dim, offset))
            offset += dim

        self.user_dense_mean: Optional["npt.NDArray[np.float32]"] = None
        self.user_dense_std: Optional["npt.NDArray[np.float32]"] = None
        self.user_dense_norm_stats: Optional[Dict[str, List[float]]] = None
        dense_total_dim = self._base_user_dense_dim
        if user_dense_mean is not None or user_dense_std is not None:
            if user_dense_mean is None or user_dense_std is None:
                raise ValueError("user_dense_mean and user_dense_std must be provided together")
            if len(user_dense_mean) != dense_total_dim or len(user_dense_std) != dense_total_dim:
                raise ValueError(
                    f"Dense norm dim mismatch: expected {dense_total_dim}, got "
                    f"mean={len(user_dense_mean)}, std={len(user_dense_std)}"
                )
            mean_arr = np.asarray(user_dense_mean, dtype=np.float32)
            std_arr = np.asarray(user_dense_std, dtype=np.float32)
            std_arr = np.where(std_arr <= 0, 1.0, std_arr).astype(np.float32, copy=False)
            self.user_dense_mean = mean_arr
            self.user_dense_std = std_arr
            self.user_dense_norm_stats = {
                'mean': mean_arr.tolist(),
                'std': std_arr.tolist(),
            }

        # Sequence column plan: {domain: ([(col_idx, feat_slot, vocab_size), ...], ts_col_idx)}
        self._seq_plan = {}
        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            sideinfo_fids = self.sideinfo_fids[domain]
            ts_fid = self.ts_fids[domain]
            side_plan = []
            for slot, fid in enumerate(sideinfo_fids):
                ci = self._col_idx.get(f'{prefix}_{fid}')
                vs = self.seq_vocab_sizes[domain][fid]
                side_plan.append((ci, slot, vs))
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            self._seq_plan[domain] = (side_plan, ts_ci)

        logging.info(
            f"PCVRParquetDataset: {self.num_rows} rows from "
            f"{len(self._parquet_files)} file(s), batch_size={batch_size}, "
            f"buffer_batches={buffer_batches}, shuffle={shuffle}")

    def _resolve_int_mask_slices(
        self,
        group: str,
        schema: FeatureSchema,
        fids: List[int],
    ) -> List[Tuple[int, int, int]]:
        slices: List[Tuple[int, int, int]] = []
        for fid in fids:
            try:
                offset, length = schema.get_offset_length(fid)
            except KeyError:
                logging.warning("Feature mask requested missing %s:%s", group, fid)
                continue
            slices.append((fid, int(offset), int(length)))
        return slices

    def _resolve_seq_mask_slots(
        self,
        seq_fids: Dict[str, List[int]],
    ) -> Dict[str, List[Tuple[int, int]]]:
        slots_by_domain: Dict[str, List[Tuple[int, int]]] = {}
        for domain, fids in seq_fids.items():
            sideinfo_fids = list(self.sideinfo_fids.get(domain, []))
            if not sideinfo_fids:
                logging.warning("Feature mask requested missing seq domain: %s", domain)
                continue
            for fid in fids:
                if fid not in sideinfo_fids:
                    logging.warning("Feature mask requested missing %s:%s", domain, fid)
                    continue
                slots_by_domain.setdefault(domain, []).append(
                    (fid, int(sideinfo_fids.index(fid)))
                )
        return slots_by_domain

    def _load_schema(self, schema_path: str, seq_max_lens: Dict[str, int]) -> None:
        """Populate per-group schema information from ``schema_path``."""
        with open(schema_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # ---- user_int: [[fid, vocab_size, dim], ...] ----
        self._user_int_cols: List[List[int]] = raw['user_int']
        self.user_int_schema: FeatureSchema = FeatureSchema()
        self.user_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._user_int_cols:
            self.user_int_schema.add(fid, dim)
            self.user_int_vocab_sizes.extend([vs] * dim)

        # ---- item_int ----
        self._item_int_cols: List[List[int]] = raw['item_int']
        self.item_int_schema: FeatureSchema = FeatureSchema()
        self.item_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._item_int_cols:
            self.item_int_schema.add(fid, dim)
            self.item_int_vocab_sizes.extend([vs] * dim)

        # ---- user_dense: [[fid, dim], ...] ----
        self._user_dense_cols: List[List[int]] = raw['user_dense']
        self.user_dense_schema: FeatureSchema = FeatureSchema()
        for fid, dim in self._user_dense_cols:
            self.user_dense_schema.add(fid, dim)

        # ---- item_dense (empty) ----
        self.item_dense_schema: FeatureSchema = FeatureSchema()

        # ---- sequence domains ----
        self._seq_cfg: Dict[str, Dict[str, Any]] = raw['seq']
        self.seq_domains: List[str] = sorted(self._seq_cfg.keys())
        self.seq_feature_ids: Dict[str, List[int]] = {}
        self.seq_vocab_sizes: Dict[str, Dict[int, int]] = {}
        self.seq_domain_vocab_sizes: Dict[str, List[int]] = {}
        self.ts_fids: Dict[str, Optional[int]] = {}
        self.sideinfo_fids: Dict[str, List[int]] = {}
        self._seq_prefix: Dict[str, str] = {}
        self._seq_maxlen: Dict[str, int] = {}

        for domain in self.seq_domains:
            cfg = self._seq_cfg[domain]
            self._seq_prefix[domain] = cfg['prefix']
            ts_fid = cfg['ts_fid']
            self.ts_fids[domain] = ts_fid

            all_fids = [fid for fid, vs in cfg['features']]
            self.seq_feature_ids[domain] = all_fids
            self.seq_vocab_sizes[domain] = {fid: vs for fid, vs in cfg['features']}

            sideinfo = [fid for fid in all_fids if fid != ts_fid]
            self.sideinfo_fids[domain] = sideinfo
            self.seq_domain_vocab_sizes[domain] = [
                self.seq_vocab_sizes[domain][fid] for fid in sideinfo
            ]

            # max_len: from seq_max_lens arg; unspecified domains fall back to 256.
            self._seq_maxlen[domain] = seq_max_lens.get(domain, 256)

    def __len__(self) -> int:
        # Ceiling per Row Group; this is an upper bound on the true batch count.
        return sum((n + self.batch_size - 1) // self.batch_size
                   for _, _, n, _ in self._rg_list)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        rg_list = self._rg_list
        if worker_info is not None and worker_info.num_workers > 1:
            rg_list = [rg for i, rg in enumerate(rg_list)
                       if i % worker_info.num_workers == worker_info.id]

        buffer: List[Dict[str, Any]] = []
        for file_path, rg_idx, _, row_indices in rg_list:
            pf = pq.ParquetFile(file_path)
            if row_indices is None:
                batch_iter = pf.iter_batches(
                    batch_size=self.batch_size,
                    row_groups=[rg_idx],
                )
            else:
                full_tbl = pf.read_row_group(rg_idx)
                filtered_tbl = full_tbl.take(pa.array(row_indices))
                batch_iter = filtered_tbl.to_batches(max_chunksize=self.batch_size)

            for batch in batch_iter:
                if batch.num_rows == 0:
                    continue
                batch_dict = self._convert_batch(batch)
                if self.shuffle and self.buffer_batches > 1:
                    buffer.append(batch_dict)
                    if len(buffer) >= self.buffer_batches:
                        yield from self._flush_buffer(buffer)
                        buffer = []
                else:
                    yield batch_dict

        if buffer:
            yield from self._flush_buffer(buffer)

        del buffer
        gc.collect()

    def _flush_buffer(
        self, buffer: List[Dict[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        """Concatenate the buffered batches, shuffle at the row level, then
        re-slice and yield batch-sized chunks.
        """
        merged: Dict[str, torch.Tensor] = {}
        non_tensor_keys: Dict[str, Any] = {}
        for k in buffer[0].keys():
            if isinstance(buffer[0][k], torch.Tensor):
                merged[k] = torch.cat([b[k] for b in buffer], dim=0)
            else:
                non_tensor_keys[k] = buffer[0][k]
        total_rows = merged['label'].shape[0]
        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
        for i in range(0, total_rows, self.batch_size):
            end = min(i + self.batch_size, total_rows)
            batch: Dict[str, Any] = {k: v[rand_idx[i:end]] for k, v in merged.items()}
            batch.update(non_tensor_keys)
            yield batch
        del merged
        buffer.clear()

    # ---- Helpers ----

    def _record_oob(
        self,
        group: str,
        col_idx: int,
        arr: "npt.NDArray[np.int64]",
        vocab_size: int,
    ) -> None:
        """Record out-of-bound indices and (optionally) clip them to 0,
        without printing to the console.
        """
        oob_mask = arr >= vocab_size
        if not oob_mask.any():
            return
        key = (group, col_idx)
        oob_vals = arr[oob_mask]
        n = int(oob_mask.sum())
        mx = int(oob_vals.max())
        mn = int(oob_vals.min())
        if key in self._oob_stats:
            s = self._oob_stats[key]
            s['count'] += n
            s['max'] = max(s['max'], mx)
            s['min_oob'] = min(s['min_oob'], mn)
        else:
            self._oob_stats[key] = {
                'count': n, 'max': mx, 'min_oob': mn, 'vocab': vocab_size,
            }
        if self.clip_vocab:
            arr[oob_mask] = 0
        else:
            raise ValueError(
                f"{group} col_idx={col_idx}: {n} values out of range "
                f"[0, {vocab_size}), actual=[{mn}, {mx}]. "
                f"Use clip_vocab=True to clip or fix schema.json")

    def dump_oob_stats(self, path: Optional[str] = None) -> None:
        """Dump out-of-bound statistics to a file if ``path`` is provided,
        otherwise to ``logging.info``.
        """
        if not self._oob_stats:
            logging.info("No out-of-bound values detected.")
            return
        lines = ["=== Out-of-Bound Stats ==="]
        for (group, ci), s in sorted(self._oob_stats.items()):
            direction = "TOO_HIGH" if s['min_oob'] >= s['vocab'] else "TOO_LOW"
            lines.append(
                f"  {group} col_idx={ci}: vocab={s['vocab']}, "
                f"oob_count={s['count']}, range=[{s['min_oob']}, {s['max']}], "
                f"{direction}")
        msg = "\n".join(lines)
        if path:
            with open(path, 'w') as f:
                f.write(msg + "\n")
            logging.info(f"OOB stats written to {path}")
        else:
            logging.info(msg)

    def _pad_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        max_len: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Pad an Arrow ``ListArray`` of ints to shape ``[B, max_len]``.

        Values <= 0 are mapped to 0 (padding). Note: the raw data contains -1
        (missing); currently treated the same way as 0 (padding).

        Returns:
            A tuple ``(padded, lengths)`` where ``padded`` has shape
            ``[B, max_len]`` and ``lengths`` has shape ``[B]``.
        """
        offsets = arrow_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        values = arrow_col.values.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

        padded = np.zeros((B, max_len), dtype=np.int64)
        lengths = np.minimum(offsets[1:] - offsets[:-1], max_len).astype(np.int64, copy=False)

        total = int(lengths.sum())
        if total > 0:
            rows = np.repeat(np.arange(B, dtype=np.int64), lengths)
            starts = np.repeat(offsets[:-1], lengths)
            lens_cumsum = np.cumsum(lengths, dtype=np.int64)
            row_offsets = np.repeat(lens_cumsum - lengths, lengths)
            cols = np.arange(total, dtype=np.int64) - row_offsets
            src = starts + cols
            padded[rows, cols] = values[src]

        padded[padded <= 0] = 0
        return padded, lengths

    # Backwards-compatible alias kept for bench_raw_dataset.py and other
    # external callers that pre-date the rename. New code should call
    # `_pad_varlen_int_column` directly.
    _pad_varlen_column = _pad_varlen_int_column

    def _pad_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        max_dim: int,
        B: int,
    ) -> "npt.NDArray[np.float32]":
        """Pad an Arrow ``ListArray<float>`` to shape ``[B, max_dim]``."""
        offsets = arrow_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        values = arrow_col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

        padded = np.zeros((B, max_dim), dtype=np.float32)
        lengths = np.minimum(offsets[1:] - offsets[:-1], max_dim).astype(np.int64, copy=False)
        total = int(lengths.sum())
        if total > 0:
            rows = np.repeat(np.arange(B, dtype=np.int64), lengths)
            starts = np.repeat(offsets[:-1], lengths)
            lens_cumsum = np.cumsum(lengths, dtype=np.int64)
            row_offsets = np.repeat(lens_cumsum - lengths, lengths)
            cols = np.arange(total, dtype=np.int64) - row_offsets
            src = starts + cols
            padded[rows, cols] = values[src]

        return padded

    def _convert_batch(self, batch: "pa.RecordBatch") -> Dict[str, Any]:
        """Convert an Arrow RecordBatch into a training-ready dict of tensors."""
        B = batch.num_rows

        # ---- meta ----
        timestamps = batch.column(self._col_idx['timestamp']).to_numpy().astype(np.int64)
        if self.is_training:
            labels = (batch.column(self._col_idx['label_type']).fill_null(0)
                      .to_numpy(zero_copy_only=False).astype(np.int64) == 2).astype(np.int64)
        else:
            labels = np.zeros(B, dtype=np.int64)
        user_ids = batch.column(self._col_idx['user_id']).to_pylist()

        # ---- user_int: write into pre-allocated buffer ----
        # Note: null -> 0 (via fill_null), -1 -> 0 (via arr<=0); missing values
        # are treated the same as padding. Features with vs==0 have no vocab
        # information and are forced to 0 on the dataset side so that the
        # model's 1-slot Embedding (created for vs=0) is never indexed out of
        # range.
        user_int = self._buf_user_int[:B]
        user_int[:] = 0
        for ci, dim, offset, vs in self._user_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('user_int', ci, arr, vs)
                else:
                    arr[:] = 0
                user_int[:, offset] = arr
            else:
                padded, _ = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    self._record_oob('user_int', ci, padded, vs)
                else:
                    padded[:] = 0
                user_int[:, offset:offset + dim] = padded
        for _, offset, length in self._masked_user_int_slices:
            user_int[:, offset:offset + length] = 0

        # ---- item_int ----
        item_int = self._buf_item_int[:B]
        item_int[:] = 0
        for ci, dim, offset, vs in self._item_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('item_int', ci, arr, vs)
                else:
                    arr[:] = 0
                item_int[:, offset] = arr
            else:
                padded, _ = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    self._record_oob('item_int', ci, padded, vs)
                else:
                    padded[:] = 0
                item_int[:, offset:offset + dim] = padded
        for _, offset, length in self._masked_item_int_slices:
            item_int[:, offset:offset + length] = 0

        # ---- user_dense ----
        user_dense = self._buf_user_dense[:B]
        user_dense[:] = 0
        for ci, dim, offset in self._user_dense_plan:
            col = batch.column(ci)
            padded = self._pad_varlen_float_column(col, dim, B)
            user_dense[:, offset:offset + dim] = padded
        if self.user_dense_mean is not None and self.user_dense_std is not None and self._base_user_dense_dim > 0:
            raw_slice = user_dense[:, :self._base_user_dense_dim]
            np.subtract(raw_slice, self.user_dense_mean, out=raw_slice)
            np.divide(raw_slice, self.user_dense_std, out=raw_slice)

        time_sincos = None
        if self._time_sincos_dim > 0:
            # Training-only jitter on sample timestamp for the global sin/cos branch.
            if self.is_training and self.time_jitter_sec > 0:
                jitter = np.random.randint(
                    -self.time_jitter_sec,
                    self.time_jitter_sec + 1,
                    size=timestamps.shape,
                ).astype(np.int64)
                ts_for_sincos = timestamps + jitter
            else:
                ts_for_sincos = timestamps
            hours = ((ts_for_sincos // 3600) % 24).astype(np.float32)
            dows = (((ts_for_sincos // 86400) + 3) % 7).astype(np.float32)
            time_sincos = self._buf_time_sincos[:B]
            np.sin(2.0 * np.pi * hours / 24.0, out=time_sincos[:, 0])
            np.cos(2.0 * np.pi * hours / 24.0, out=time_sincos[:, 1])
            np.sin(2.0 * np.pi * dows / 7.0, out=time_sincos[:, 2])
            np.cos(2.0 * np.pi * dows / 7.0, out=time_sincos[:, 3])
            user_dense[:, self._time_sincos_offset:self._time_sincos_offset + 4] = time_sincos

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'user_dense_feats': torch.from_numpy(user_dense.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.zeros(B, 0, dtype=torch.float32),
            'label': torch.from_numpy(labels),
            'timestamp': torch.from_numpy(timestamps),
            'user_id': user_ids,
            '_seq_domains': self.seq_domains,
        }
        if time_sincos is not None:
            result['time_sincos'] = torch.from_numpy(time_sincos.copy())

        # ---- Sequence features: fused padding directly into the 3D buffer ----
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            side_plan, ts_ci = self._seq_plan[domain]

            # Write directly into the pre-allocated 3D buffer.
            out = self._buf_seq[domain][:B]
            out[:] = 0
            lengths = self._buf_seq_lens[domain][:B]
            lengths[:] = 0

            # Vectorized path: pad each side-info column in numpy (without
            # per-row Python loops), then write into the pre-allocated 3D buffer.
            col_data = []
            for ci, slot, vs in side_plan:
                col = batch.column(ci)
                padded, col_lens = self._pad_varlen_int_column(col, max_len, B)
                out[:, slot, :] = padded
                np.maximum(lengths, col_lens, out=lengths)
                col_data.append((slot, vs, ci))

            # Values <= 0 -> 0.
            out[out <= 0] = 0

            # Check out-of-bound values per feature's vocab_size.
            # vs==0 means no vocab info; force the whole slice to 0 so that
            # the model's 1-slot Embedding is never indexed out of range.
            for slot, vs, ci in col_data:
                slice_c = out[:, slot, :]
                if vs > 0:
                    self._record_oob(f'seq_{domain}', ci, slice_c, vs)
                else:
                    slice_c[:] = 0
            for _, slot in self._masked_seq_slots.get(domain, []):
                out[:, slot, :] = 0

            result[domain] = torch.from_numpy(out.copy())
            result[f'{domain}_len'] = torch.from_numpy(lengths.copy())

            # Time bucketing.
            time_bucket = self._buf_seq_tb[domain][:B]
            time_bucket[:] = 0
            ts_padded = np.zeros((B, max_len), dtype=np.int64)
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                ts_padded, _ = self._pad_varlen_int_column(ts_col, max_len, B)

                ts_expanded = timestamps.reshape(-1, 1)
                time_diff = np.maximum(ts_expanded - ts_padded, 0)
                # np.searchsorted returns values in [0, len(BUCKET_BOUNDARIES)].
                # After +1 the nominal range is [1, len(BUCKET_BOUNDARIES)+1];
                # the upper bound only appears when time_diff exceeds the
                # largest boundary (~1 year) and would index past
                # nn.Embedding(NUM_TIME_BUCKETS=len(BUCKET_BOUNDARIES)+1).
                # Clip raw result to [0, len(BUCKET_BOUNDARIES)-1] so the final
                # bucket id (after +1) stays within [1, len(BUCKET_BOUNDARIES)]
                # and is always a valid Embedding index. Time-diffs beyond the
                # largest boundary collapse into the last bucket.
                raw_buckets = np.clip(
                    np.searchsorted(BUCKET_BOUNDARIES, time_diff.ravel()),
                    0, len(BUCKET_BOUNDARIES) - 1,
                )
                buckets = raw_buckets.reshape(B, max_len) + 1
                buckets[ts_padded == 0] = 0
                time_bucket[:] = buckets

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
            result[f'{domain}_timestamp'] = torch.from_numpy(ts_padded.copy())

        return result


def get_pcvr_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    num_workers: int = 16,
    prefetch_factor: int = 4,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    split_strategy: str = 'strict_row_time',
    use_time_sincos: bool = False,
    time_jitter_sec: int = 0,
    use_dense_norm: bool = False,
    dense_norm_eps: float = 1e-6,
    masked_user_int_fids: Optional[Any] = None,
    masked_item_int_fids: Optional[Any] = None,
    masked_seq_fids: Optional[Any] = None,
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create train / valid DataLoaders from raw multi-column Parquet files.

    By default the validation split follows ``lyf_taac`` and takes the newest
    rows globally by timestamp (``strict_row_time``). ``rg_order`` preserves
    the original row-group tail split for side-by-side comparison.

    Returns:
        A tuple ``(train_loader, valid_loader, train_dataset)``. The third
        element is returned so the caller can access the feature schema
        (``user_int_schema``, ``item_int_schema``, ...) needed to construct
        the model.
    """
    random.seed(seed)

    train_rg_list, valid_rg_list, split_meta = build_row_group_split(
        data_dir=data_dir,
        valid_ratio=valid_ratio,
        train_ratio=train_ratio,
        split_strategy=split_strategy,
    )
    train_rows = int(split_meta['train_rows'])
    valid_rows = int(split_meta['valid_rows'])

    dense_norm_stats = None
    if use_dense_norm:
        dense_norm_stats = compute_user_dense_stats(
            schema_path=schema_path,
            rg_list=train_rg_list,
            eps=dense_norm_eps,
        )
        if dense_norm_stats is not None:
            logging.info(
                "Enabled user-dense normalization (z-score) with train-only stats"
            )
        else:
            logging.info("Dense normalization requested but no user_dense features found")

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        row_group_list=train_rg_list,
        clip_vocab=clip_vocab,
        use_time_sincos=use_time_sincos,
        time_jitter_sec=time_jitter_sec,
        user_dense_mean=dense_norm_stats['mean'] if dense_norm_stats else None,
        user_dense_std=dense_norm_stats['std'] if dense_norm_stats else None,
        masked_user_int_fids=masked_user_int_fids,
        masked_item_int_fids=masked_item_int_fids,
        masked_seq_fids=masked_seq_fids,
    )

    use_cuda = torch.cuda.is_available()
    _train_kw = {}
    if num_workers > 0:
        _train_kw['persistent_workers'] = True
        _train_kw['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(
        train_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )

    valid_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        row_group_list=valid_rg_list,
        clip_vocab=clip_vocab,
        use_time_sincos=use_time_sincos,
        user_dense_mean=dense_norm_stats['mean'] if dense_norm_stats else None,
        user_dense_std=dense_norm_stats['std'] if dense_norm_stats else None,
        masked_user_int_fids=masked_user_int_fids,
        masked_item_int_fids=masked_item_int_fids,
        masked_seq_fids=masked_seq_fids,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=None,
        num_workers=0, pin_memory=use_cuda,
    )

    logging.info(f"Parquet train: {train_rows} rows, valid: {valid_rows} rows, "
                 f"batch_size={batch_size}, buffer_batches={buffer_batches}")
    train_dataset.user_dense_norm_stats = dense_norm_stats

    return train_loader, valid_loader, train_dataset
