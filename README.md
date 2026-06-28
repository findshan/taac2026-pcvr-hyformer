# PCVRHyFormer — TAAC 2026 Solution

A self-contained PyTorch implementation of **PCVRHyFormer**, the architecture
behind our submission to the TAAC 2026 (Tencent Advertising Algorithm
Competition) preliminary round. Achieved **platform AUC = 0.829074** on the
official leaderboard for post-click conversion-rate (pCVR) prediction.

This repository ships the final model (single model, no ensemble) together
with training, inference, and the original hyperparameters.

---

## Highlights

- **HyFormer block** — alternating self-attention + cross-attention with
  rotary positional embeddings (RoPE) and SwiGLU FFN.
- **NS Token tokenizer** — per-feature-group quantization that turns dense /
  categorical user & item features into a fixed set of "NS tokens" that mix
  with sequence tokens inside the transformer.
- **Typed aligned pool** — separate learnable pooling temperatures for
  statistic-typed and quantile-typed user features (`aligned_stat_fids` /
  `aligned_quantile_fids`), the single largest source of measured lift over
  the baseline (~+0.005 platform AUC at validation).
- **RankMixer NS tokenizer** — token-mixing variant of the NS pipeline that
  shares parameters across feature groups.
- **Sparse + dense parameter split** — embedding tables train with sparse
  Adagrad (`sparse_lr=0.05`), the rest with dense AdamW.
- **bf16 mixed precision** end-to-end.

---

## Results

| Model | Platform AUC | Note |
|---|---:|---|
| Official baseline | ~0.823 | Tencent-provided starter code |
| PCVRHyFormer (this repo) | **0.829074** | Single model, no ensemble |

See [`docs/RESULTS.md`](docs/RESULTS.md) for the full ablation history.

---

## Repository Layout

```
.
├── src/
│   ├── model.py          # PCVRHyFormer + all blocks (RoPE attn, SwiGLU, RankMixer, NS tokenizers)
│   ├── dataset.py        # FeatureSchema + PCVRParquetDataset (IterableDataset over Parquet)
│   ├── trainer.py        # Sparse Adagrad + dense AdamW, bf16, eval loop, ckpt management
│   ├── train.py          # argparse entry, builds dataset → model → trainer
│   ├── infer.py          # Standalone inference entry point
│   ├── utils.py          # set_seed, EarlyStopping, logger
│   └── ns_groups.json    # NS-token feature grouping
├── scripts/run.sh        # Reference launcher with the winning hyperparameters
├── docs/
│   ├── ARCHITECTURE.md   # Model architecture deep dive
│   ├── DATA_FORMAT.md    # Parquet + schema.json format spec
│   └── RESULTS.md        # Leaderboard history & ablation table
├── LICENSE               # MIT
└── README.md             # this file
```

---

## Installation

```bash
git clone https://github.com/<your-org>/taac2026-pcvr-hyformer
cd taac2026-pcvr-hyformer
pip install torch>=2.0 pyarrow pandas numpy tensorboard
```

A CUDA-capable GPU with ≥24 GB memory is recommended (one A100 / V100-32G
will fit the default config comfortably).

---

## Quick Start

The training script expects the data layout described in
[`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

```bash
TRAIN_DATA_PATH=/path/to/parquet_dir \
TRAIN_CKPT_PATH=./ckpts \
TRAIN_LOG_PATH=./logs \
bash scripts/run.sh
```

The launcher passes every winning hyperparameter on the command line — read
[`scripts/run.sh`](scripts/run.sh) to see exactly what was used.

### Environment variables

| Var | Purpose | Required |
|---|---|---|
| `TRAIN_DATA_PATH` | Parquet directory containing `schema.json` and shards | ✅ |
| `TRAIN_CKPT_PATH` | Where checkpoints will be written | ✅ |
| `TRAIN_LOG_PATH` | Where logs will be written | ✅ |
| `TRAIN_TF_EVENTS_PATH` | TensorBoard events directory | optional |

### Inference

```bash
MODEL_OUTPUT_PATH=./ckpts/<best_ckpt_dir> \
EVAL_DATA_PATH=/path/to/eval_parquet \
EVAL_RESULT_PATH=./predictions \
python src/infer.py
```

---

## Architecture (one-paragraph version)

`PCVRHyFormer` mixes **sequence tokens** (per-event embeddings of four user
behaviour sequences `seq_a/b/c/d`) with **NS tokens** (a fixed number of
"summary tokens" produced by the NS-token tokenizer over user-level and
item-level dense / categorical features). The mixed token sequence is
processed by a stack of `MultiSeqHyFormerBlock` modules — each block applies
RoPE-equipped multi-head self-attention with relative-time bias, then a
SwiGLU feedforward. A final cross-attention head pools the sequence
representation against the candidate-item token to produce the pCVR logit.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full breakdown.

---

## Known differences vs. the competition submission

The trainer in this repository contains **one intentional fix** compared to
the version that produced the 0.829074 platform score:

> The `best_logloss` checkpoint save block in
> `src/trainer.py::_handle_validation_result` was moved **before** the
> AUC-based early-return, so that a checkpoint with the lowest validation
> log-loss is now saved independently of whether AUC also improves at that
> step.

In the competition submission, that block sat *after* the early-return, so
the `*.best_logloss` directory was only ever written on steps where AUC also
improved — a bug we discovered post-deadline. The fix matches the
documented intent and is safe; the model weights, training config, and data
pipeline are otherwise identical.

If you want bit-for-bit reproduction of the competition run, revert that
block to its post-early-return position.

---

## Reproducibility note

The training data (≈ tens of GB of TAAC-2026 user-behaviour parquet) is
**not redistributed here** — it is the property of the competition organisers.
The code is published for reference and for re-use on any pCVR-style task
that fits the documented schema.

---

## Citation

If this work is useful to you, please cite it as:

```
@software{taac2026_pcvr_hyformer,
  author  = {findshan},
  title   = {{PCVRHyFormer}: A self-contained {HyFormer} solution for {TAAC 2026}},
  year    = {2026},
  url     = {https://github.com/<your-org>/taac2026-pcvr-hyformer}
}
```

---

## License

Released under the [MIT License](LICENSE).
