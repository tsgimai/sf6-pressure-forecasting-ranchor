# RANCHOR: simulated SF6 compartment pressure forecasting

This repository accompanies *Pressure Forecasting for SF6 Gas Compartments Under Observation Spikes and Gas Removal: A Simulation Study*. The records are **synthetic simulations** of one compartment, not field measurements or a validation on operating equipment.

## Contents

- `data/primary/`: saved 32-physical-seed independent confirmation arrays, per-seed and model metrics, and contrasts for RANCHOR versus fixed-weight MO-LGA under exponential and rectangular observation artifacts. These files come from `ranchor_confirm.zip`; the original workspace-bound generation script and machine-specific path manifest are omitted.
- `data/factorial/data/` and `data/factorial/models/`: saved four-group relation-factorial data, predictions, fitted states, and contrasts. These are extracted from the original factorial evidence bundle; machine-specific provenance files are omitted.
- `figures/data/`: numerical data used in manuscript figures.
- `reproduction/`: portable simulation, training, continuation, scoring, selection, and factorial-replay code. The full paper-scale training recipe has **not** been rerun as part of this release. The smoke check only exercises code flow.

## Replay saved factorial analyses

With Python 3.12 and NumPy installed:

```text
python -B reproduction/replay_factorial.py --data data/factorial/data
```

This recomputes saved-array metrics and contrasts without refitting models. The output is a numerical replay, not an independent experiment or field validation.

## Training dependency

The model code uses the original [LGA implementation](https://github.com/dongbeank/LGA) at commit `b6bc25c17dfa8d7f0188607c381a65b2dbbdf2da`. That upstream repository does not state a redistribution license, so its files are **not** included here. To run training, obtain the upstream repository yourself and place `models/PatchTST.py` and `layers/{PatchTST_backbone.py,PatchTST_layers.py,RevIN.py}` under `reproduction/vendor/lga/` with the same relative paths. `reproduction/requirements.txt` records the Python dependencies. ConFIG-derived files retain their MIT notice in `reproduction/kernels/vendor/LICENSE`.

The release makes the saved simulation results inspectable and the stated numerical replay executable. It does not claim complete recreation of the final trained checkpoints from scratch or results outside the simulated regimes.
