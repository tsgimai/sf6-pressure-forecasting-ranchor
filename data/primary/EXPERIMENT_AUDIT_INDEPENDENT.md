# Independent confirmation audit

**Date:** 2026-11-26  
**Audit class:** deterministic checks plus secondary same-family review (provisional)  
**Evaluation type:** simulation-only synthetic proxy

## Verdict: WARN / partial claim support

The hash chain, data generation, prediction files and metric recomputation are
consistent. The independent cohort supports a restricted simulation result for
the positive disturbance increment, but it does not establish a joint
improvement in response fidelity and disturbance robustness.

## Integrity checks

### Ground-truth provenance: PASS

The script generates `x` and `y` from the frozen GIS simulation kernel through
`O.data_for` (lines 193--205 of `confirm_independent.py`). The targets are not
constructed from either model's predictions. The pressure-spike function changes
the observed pressure channel only; the target and temperature channel are
checked to remain equal between `rect` and `exp`.

### Leakage and selection: PASS, with scope qualification

The new physical seeds are `1668930001`--`1668930032` (line 38), and the seed
audit rejects overlap with recorded workflow seeds (lines 75--116). The freeze
manifest stores the H normalization and the M11/RANCHOR checkpoint hashes before
generation (lines 129--163). No H predictions or DEV scores are used to select a
parameter in this confirmation. The checkpoints and all prediction hashes were
independently recomputed and matched.

### Metric computation: PASS

Normal, overall, response and positive-increment metrics are computed from the
target residuals (lines 259--276). The paired contrast is RANCHOR minus M11 and
is bootstrapped over 32 physical seeds after averaging the three fixed
initializers (lines 299--313). No model-output self-normalization is used.

### Scope: WARN

The scorer retains ongoing windows and excludes nonlinear cases (line 260), so
the result covers the four retained linear mechanism cases in the synthetic
library. The interval conditions on three fitted initializers and resamples only
physical seeds; it does not quantify training-initialization uncertainty.

## What the independent result supports

For the exponential artifact, RANCHOR minus M11 is **-4.4349 Pa** for $I^+$ with
95% bootstrap interval **[-7.5433, -1.7658] Pa**. This supports a restricted
simulation-conditioned reduction in positive disturbance increment. Exponential
normal and overall MAE also decrease, but these are secondary outcomes.

## What it does not support

Exponential response error changes by **-2.4446 Pa** with interval
**[-7.2109, 2.8260] Pa**, which crosses zero. Therefore the prespecified joint
claim (response improvement plus reduced disturbance increment) is not
established. The rectangular response and increment intervals also cross zero.
The three initializers do not all improve $I^+$; their deltas are
[-3.3888, +2.8152, -12.7310] Pa. No field-sensor, real-GIS, calibration,
emission, or warning-utility conclusion follows.

## Claim routing

- `C1`: RANCHOR can reduce $I^+$ under this exponential synthetic artifact — **supported with simulation qualifier**.
- `C2`: RANCHOR improves physical response fidelity — **partial/unresolved**.
- `C3`: RANCHOR is generally robust or field-ready — **unsupported**.
- `C4`: RANCHOR establishes IEEE Sensors Journal-level novelty or acceptance — **not assessed by this experiment**.

The `test_accessed` flags in the generated evaluation metadata were corrected
from `false` to `true` after execution; this metadata-only change is recorded in
`METADATA_CORRECTION.json`. Data, checkpoints, predictions, metrics and frozen
source hashes were unchanged.
