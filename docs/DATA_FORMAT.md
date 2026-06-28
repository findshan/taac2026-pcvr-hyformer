# Data Format

The training script (`src/train.py`) expects a directory pointed at by
`TRAIN_DATA_PATH` containing two things:

1. A `schema.json` describing every feature group.
2. A set of `*.parquet` shards holding the actual rows.

## Directory layout

```
$TRAIN_DATA_PATH/
├── schema.json
├── part-00000.parquet
├── part-00001.parquet
└── ...
```

## `schema.json`

A JSON file with the four feature-group schemas the model needs to know
about. Each schema is the serialised form of `dataset.FeatureSchema` —
ordered `(feature_id, offset, length)` triples plus a `total_dim`.

```json
{
  "user_int_schema":   { "entries": [[fid, offset, length], ...], "total_dim": N1 },
  "user_dense_schema": { "entries": [[fid, offset, length], ...], "total_dim": N2 },
  "item_int_schema":   { "entries": [[fid, offset, length], ...], "total_dim": N3 },
  "item_dense_schema": { "entries": [[fid, offset, length], ...], "total_dim": N4 },
  "seq_schemas": {
    "seq_a": { "entries": [...], "total_dim": Na },
    "seq_b": { "entries": [...], "total_dim": Nb },
    "seq_c": { "entries": [...], "total_dim": Nc },
    "seq_d": { "entries": [...], "total_dim": Nd }
  },
  "user_int_vocab_sizes":   [v0, v1, ...],
  "user_dense_dim":         N2,
  "item_int_vocab_sizes":   [...],
  "item_dense_dim":         N4,
  "seq_vocab_sizes": {
    "seq_a": [...],
    "seq_b": [...],
    "seq_c": [...],
    "seq_d": [...]
  }
}
```

### Field definitions

| Group | What it is |
|---|---|
| `user_int_schema` | Categorical user-side features (gender, age bucket, etc.) — each entry can be a scalar (`length=1`) or a fixed-length array (`length=K`) |
| `user_dense_schema` | Continuous user-side features (numeric stats, normalised counts) |
| `item_int_schema` | Categorical item-side features (item id hashes, category labels, tags) |
| `item_dense_schema` | Continuous item-side features |
| `seq_schemas[domain]` | Per-sequence schema describing what fields are stored at each event of `seq_a/b/c/d` |
| `*_vocab_sizes` | Embedding-table sizes — one entry per scalar position in the corresponding int schema |

The `entries` list inside each schema is **ordered**; downstream code reads
the parquet's flattened tensor and slices it using `(offset, length)` from
the same schema. Adding a new feature is just: append a row to a parquet
shard, append the matching entry to the schema, append its vocab size.

## Parquet rows

Each row corresponds to one (user, candidate-item) interaction with a
binary `label` (1 = converted, 0 = not). Required columns (names are the
defaults parsed by `dataset.PCVRParquetDataset`):

| Column | Type | Notes |
|---|---|---|
| `label` | int | 0/1, the pCVR target |
| `sample_timestamp` | int | Unix seconds, used by relative-time encodings |
| `user_int_array` | list\<int\> | Flattened, total length = `user_int_schema.total_dim` |
| `user_dense_array` | list\<float\> | Total length = `user_dense_schema.total_dim` |
| `item_int_array` | list\<int\> | Total length = `item_int_schema.total_dim` |
| `item_dense_array` | list\<float\> | Total length = `item_dense_schema.total_dim` |
| `seq_a_int_array` / `seq_a_float_array` | list\<int\> / list\<float\> | Per-event values for behaviour stream `seq_a`, repeated for `seq_b`, `seq_c`, `seq_d` |
| `seq_a_timestamp` | list\<int\> | Per-event timestamps (Unix seconds) for `seq_a`; same for the other streams |

Sequence columns may be variable-length per row; the dataset pads to
`--seq_max_lens seq_a:256, seq_b:256, seq_c:512, seq_d:512` at load time
and stores the original length in a per-batch length tensor.

## Behaviour sequences `seq_a/b/c/d`

The four streams correspond to four different user behaviour types (the
exact mapping is competition-specific). All four use the same per-event
schema shape: a few int columns (item id, action type, etc.) and a few
dense columns (dwell time, ratios). The model never assumes one stream is
"more important" than another — only the per-domain `MultiSeqQueryGenerator`
weights differ across the four.

## Building your own schema

If you want to use this code on a different parquet corpus, the minimum
viable path is:

1. Decide which fields are user-int, user-dense, item-int, item-dense, and
   what your four sequence types are.
2. Write a `schema.json` with the structure above, picking arbitrary
   integer fids (they only need to be unique within a group).
3. Ship the parquet shards alongside.
4. Update `src/ns_groups.json` to group the new fids into NS-token groups
   (one group becomes one NS token at the tokenizer level).
5. Adjust the `--aligned_stat_fids` / `--aligned_quantile_fids` flags in
   `scripts/run.sh` to point at your numeric fids if you want the typed
   aligned pool to apply.

## Inference

`src/infer.py` reads its input directory from `EVAL_DATA_PATH` and the
model weights from `MODEL_OUTPUT_PATH` (path of a checkpoint directory).
Output goes to `EVAL_RESULT_PATH`.
