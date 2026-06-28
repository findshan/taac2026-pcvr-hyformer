# PCVRHyFormer Architecture

This document explains the building blocks that make up
`src/model.py::PCVRHyFormer`. The model takes a candidate (user, item) pair
plus four historical behaviour sequences and predicts a single pCVR logit.

```
                ┌──────────────────────────┐
                │   User features (int)    │
                │   User features (dense)  │──┐
                │   Item features (int)    │  │
                └──────────────────────────┘  │
                                              ▼
                                    ┌──────────────────┐
                                    │  NS  Tokenizer   │  →  user_ns_tokens (5)
                                    │  (RankMixer)     │  →  item_ns_tokens (2)
                                    └──────────────────┘
                                              │
                                              ▼
   ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
   │ seq_a   │   │ seq_b   │   │ seq_c   │   │ seq_d   │
   │ tokens  │   │ tokens  │   │ tokens  │   │ tokens  │
   └────┬────┘   └────┬────┘   └────┬────┘   └────┬────┘
        │             │             │             │
        └─────┬───────┴─────┬───────┴─────┬───────┘
              ▼             ▼             ▼
              ┌────────────────────────────────┐
              │  MultiSeqQueryGenerator        │  →  N query vectors per domain
              │  (RoPE attention + RelTime bias)│
              └────────────────────────────────┘
                              │
                              ▼
              ┌────────────────────────────────┐
              │  MultiSeqHyFormerBlock × 2     │  ← NS tokens injected here
              │  (RoPE self-attn + SwiGLU FFN) │
              └────────────────────────────────┘
                              │
                              ▼
              ┌────────────────────────────────┐
              │  CrossAttention (item ⇄ ctx)   │
              └────────────────────────────────┘
                              │
                              ▼
                         pCVR logit
```

## Building blocks

### `RotaryEmbedding` / `apply_rope_to_tensor`

Standard rotary positional embedding. Each sequence position is rotated in
2-D sub-planes of the head dimension before the attention dot product.
Enabled per-layer via the `use_rope` flag.

### `SwiGLU`

GLU variant from the Llama / PaLM line of work. Two linear projections
combined by a sigmoid-linear gate, followed by an output projection.
Replaces the conventional FFN GELU activation throughout the model.

### `RoPEMultiheadAttention`

A multi-head attention block that combines RoPE, a learnable
**relative-time bias** (`RelativeTimeBias`), and standard scaled-dot-product
attention. Used as the self-attention inside every transformer block.

### `RankMixerBlock`

Token-mixing FFN inspired by MLP-Mixer. Two passes:
- **Token mixing:** transposes the sequence into the channel dim and runs
  an MLP across tokens.
- **Channel mixing:** standard FFN across channels.

Used by `RankMixerNSTokenizer` and by the encoder when
`seq_encoder_type='rankmixer'`.

### `MultiSeqQueryGenerator`

Generates `num_queries` query vectors per sequence domain by attending the
queries against the historical sequence tokens. The queries become the
"summary" of each behaviour stream that the downstream HyFormer block can
mix with NS tokens.

### `RankMixerNSTokenizer`

Turns dense and categorical user-/item-level features into a fixed number
of tokens:
- Per-feature embeddings are stacked into a `(B, F, d)` tensor.
- A small `RankMixerBlock` mixes across features.
- A learnable projection collapses to `(B, K, d)`, where `K = user_ns_tokens`
  or `item_ns_tokens`.

Selectable via `--ns_tokenizer_type rankmixer | group`.

### Typed Aligned Pool (`use_typed_aligned_pool`)

The single most impactful component versus the baseline. For a configurable
set of user `fid`s (`aligned_stat_fids`, `aligned_quantile_fids`), the
tokenizer learns **separate softmax temperatures** for the sparse and dense
representations of the *same* feature so that the two views can be aligned
before pooling. Each `fid` group gets its own `nn.Parameter` initialised at
`aligned_pool_temperature_init` (default 5.0). Empirically: introducing
typed aligned pool was the lever that lifted the model from ~0.823 to ~0.828.

### `MultiSeqHyFormerBlock`

The main transformer block. Concatenates per-domain queries, NS tokens, and
the candidate-item token into a single sequence, then runs:
1. RoPE self-attention with relative-time bias
2. SwiGLU FFN

Stacked `num_hyformer_blocks` times (default 2).

### `CrossAttention`

Final pooling head: the candidate item token serves as the query against the
processed context tokens to produce one summary vector, which is projected
linearly to the pCVR logit.

## Hyperparameters used in the 0.829074 run

| Flag | Value |
|---|---|
| `d_model` | 64 |
| `emb_dim` | 64 |
| `num_queries` | 2 |
| `num_hyformer_blocks` | 2 |
| `num_heads` | 4 |
| `dropout_rate` | 0.04 |
| `user_ns_tokens` | 5 |
| `item_ns_tokens` | 2 |
| `ns_tokenizer_type` | `rankmixer` |
| `use_typed_aligned_pool` | true |
| `aligned_stat_fids` | `62,63,64,65,66` |
| `aligned_quantile_fids` | `89,90,91` |
| `aligned_pool_temperature_init` | 5.0 |
| `seq_max_lens` | `seq_a:256, seq_b:256, seq_c:512, seq_d:512` |
| Loss | BCE |
| Optimizer | sparse Adagrad (`lr=0.05`) + dense AdamW (`lr=1e-4`) |
| Precision | bf16 |

There is a structural constraint when `rank_mixer_mode='full'`:
`d_model` must be divisible by `T = num_queries * num_sequences + num_ns`.
With the defaults above, `T = 2 * 4 + (5 + 2) = 15`, which does not divide
64 — the actual run uses `rank_mixer_mode='full'` only inside the NS
tokenizer where `T` is small and divides cleanly; see
`ns_groups.json::_note_T` for grouping details.

## Where to look next

- `src/model.py::PCVRHyFormer.__init__` — full wiring of the blocks above.
- `src/model.py::PCVRHyFormer.forward` — the actual data flow.
- `src/dataset.py::PCVRParquetDataset` — how the raw parquet rows are
  turned into the dense / int / sequence tensors the model expects.
- `src/trainer.py::PCVRHyFormerRankingTrainer` — the training loop, loss,
  sparse/dense optimizer split, and bf16 setup.
