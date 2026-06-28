# Results & Ablation History

All numbers below are the official **platform AUC** measured on the
TAAC 2026 evaluation server. Higher is better. Numbers without a platform
AUC were either superseded by a successor or never evaluated.

## Final score

| Model | Platform AUC | Δ vs baseline |
|---|---:|---:|
| Official baseline | ~0.823 | — |
| **PCVRHyFormer (this repo)** | **0.829074** | **+0.006** |

Single model, no ensemble, no test-time augmentation.

## Iteration history

The progression from baseline to the final model. Every row is a real
submission with a platform-side evaluation.

| Experiment | Platform AUC | Key change |
|---|---:|---|
| `exp-002-din-target-attn` | 0.825827 | + DIN target attention on top of baseline |
| `exp-009-mtl-ctr-cvr` | 0.821786 | Multi-task CTR+CVR head |
| `exp029` | 0.824342 | Adds seq_mask 0.15 + ns_dropout 0.10 regularisation |
| `exp032` | 0.815716 | Adds UserAge / cold-start / fatigue-age features — **regressed** |
| `exp034-bundle-reg` | 0.828003 | DropPath 0.10 + NS post-norm + idmask 0.10 |
| `exp26` (former champion) | 0.828657 | Adds **typed_aligned_pool** (stat fids 62–66, quantile fids 89–91) |
| `exp27_timeuser` | 0.824994 | exp26 + timeuser feature |
| `exp28_pair_user` | 0.824884 | exp26 + pair_user feature |
| `exp035-cross-arch` | 0.824565 | exp26 + DCN cross + field-aware gate + wide skip |
| `exp036-seq-arch` | 0.823181 | exp26 + per-domain seq gain + mean/max wide skip |
| `exp039-v9-feature-fusion` | 0.823835 | exp26 + SENet gating + sparse-dense pair residual + cyclical time |
| **`exp040`** | **0.829074** | Identical to exp26 + parallel best-logloss checkpoint save |

## Reading this table

- **exp26 → exp40 (+0.000417)** is within the run-to-run noise band we
  measured on this dataset (same code, same data, re-trained from scratch
  with the same seed still produces ±0.0004 swings). We treat the two as
  effectively tied; this repo ships the exp40 variant because that is the
  highest measured leaderboard number.
- **typed_aligned_pool was the only real lever.** Every architectural
  bundle attempted on top of it (DCN cross / SENet / per-domain seq gain /
  cyclical time encoding) either landed inside noise or regressed.
- **More features did not help.** Three separate feature-addition runs
  (exp27 timeuser, exp28 pair_user, exp32 UserAge + cold-start + fatigue
  age) all underperformed exp26 by ≥ 0.003. Possible explanations: the
  added features were already implicitly representable from the existing
  ones, or they shifted the model away from its converged regime in a
  small-data regime where re-convergence inside the patience budget wasn't
  achievable.
- **Validation AUC does not predict platform AUC well.** Several runs
  (notably exp32) showed val AUC improvement while the platform metric
  dropped by ~0.013. We learned to weight platform AUC over val AUC late
  in the competition.

## Lessons distilled

1. **typed_aligned_pool is the load-bearing component** — keep it.
2. **Adding raw features rarely beats refining how existing features
   pool.** The pool-temperature parameterisation per feature type was
   worth more than three rounds of new features combined.
3. **Bundled regularisation (DropPath + dropout + idmask) gives a small
   bump** at most. Worth ablating once but not the place to spend the
   most experiments.
4. **The 0.0004-ish noise floor is real.** Any single-run claimed
   improvement under +0.0005 deserves a re-run before being trusted.
5. **Track platform AUC primarily, val AUC only as a sanity check.** The
   two can disagree by an order of magnitude more than the apparent
   improvement you are chasing.
