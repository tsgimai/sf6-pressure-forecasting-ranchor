# Independent confirmation plan: Response-Anchored MO-LGA

**Status before run:** frozen exploratory candidate; no manuscript claim is made.

## Purpose

Test whether the already-trained Response-Anchored MO-LGA checkpoints retain the
H-cohort improvement against the frozen fixed-weight M11 baseline on a new,
non-overlapping synthetic physical-seed cohort.

## Frozen protocol

- New physical seeds: `1668930001` through `1668930032` (32 seeds).
- Conditions: IDs `[0, 2, 5]`, matching the frozen H protocol.
- Training initializers: `79821`, `79822`, `79823`; no retraining, no tuning.
- Models: Response-Anchored checkpoints from
  `research-workflow/moga_response_anchor_20261126/training/*/EPOCH_06.pt`;
  baseline M11 checkpoints from the immutable H freeze manifest.
- Normalization: the frozen H normalization, fixed before H generation.
- Stress cases: `rect` and `exp`, with the same pressure-spike construction as H.
- Primary metrics: exponential-stress `response` and `I_plus`; lower is better.
- Analysis unit: physical seed, then paired RANCHOR minus M11 deltas. Bootstrap
  uses 5,000 resamples of the 32 physical-seed deltas; this is a descriptive CI,
  not a claim of field-level uncertainty.
- No H predictions, H scores, or DEV scores are used to choose parameters.

## Evidence boundary

The data are simulation outputs. A positive result can support only a
simulation-conditioned robustness claim. It cannot establish field performance,
real sensor drift behavior, or IEEE Sensors Journal acceptance.
