# STEP 0: Existing Q-Aug Pipeline Audit

## Pipeline summary

`01_data_prep.py` loads the ULB transaction table, fits one `MinMaxScaler` on
all 30 feature columns and uses mutual information computed on the full labeled
dataset to select the top eight qubit features. Fraud rows are then split once
with a random 80/20 split into `fraud_train.csv` and
`fraud_fidelity_holdout.csv`. The same script also writes one random 80/20
classifier split and one chronological 80/20 split by `Time`.

`02_qgan_experiments.py` and the related generator scripts train an 8-qubit
angle-`RY` VQC. Each variational layer has trainable `RY` and `RZ` rotations on
all qubits followed by ring CNOTs. The generator returns an 8-dimensional
decoded vector in `[0, 1]`; its trainable generator parameter count is 16 per
layer plus the decoder parameters. The classical GAN in
`03_conditional_reassembly.py` is an 8-to-32-to-32-to-8 MLP generator, but its
capacity is not actually equal to either VQC variant without an explicit count.

## (a) How 8 generated features become 30 features

`03_conditional_reassembly.py` uses `ConditionalManifoldReassembler`. It fits
nearest neighbors on **real training frauds** in the normalized eight-feature
core. For every generated core point it takes a distance-weighted mean of the
remaining 22 features from the five nearest real frauds, adds local Gaussian
perturbation, clips to `[0, 1]`, combines the eight generated core columns with
those 22 reconstructed columns, and inverse-transforms back to the original
30-feature scale. The row is labeled `Class = 1`.

This is a conditional, training-data-dependent reassembly, not a fully
30-dimensional generator. It can also reproduce near-neighbor information;
therefore nearest-training-fraud distance must be measured and the reassembler
must be refit inside every rigorous fold.

## (b) Data used for fidelity and depth selection

The fixed fidelity evaluation in `02_evaluate_holdout.py` and
`03_evaluate_30d_fidelity.py` uses `fraud_fidelity_holdout.csv`, created by a
single random 20% fraud split. However, the scaler and mutual-information
feature ranking were fit using the full dataset, including that holdout. The
generator search in `02_qgan_experiments.py` evaluates its candidates against
the generator-training frauds, and `07_quantum_generator_search.py` describes
validation fidelity but does not establish a nested, fold-local selection
protocol.

The published 2-layer choice is therefore not selected solely from a temporal
validation set. `13_feature_maps_and_depth_ablation.py` evaluates 2/3/4-layer
variants against the same fixed random fraud holdout, while
`14_evaluate_4layer_downstream.py` trains a 4-layer model on the prepared fraud
training data and compares downstream results on the already-defined random
and chronological splits. This is post-hoc architecture evidence, not a
pre-registered fold-local choice. The rigorous experiment will pre-fix both
2-layer and 4-layer conditions and will not select between them using test
folds.

## (c) Existing result inconsistencies and threats

- `results/final_report.md` reports chronological Q-Aug AUC-ROC as `0.98995`,
  while `results/optimization_report.md` reports `0.9894` and
  `results/final_comparison.csv` reports a five-seed mean of `0.989416`.
- The reports cite multiple incompatible AUPRC values for the same broad
  conditions: Q-Aug/SMOTE results include `0.8585`/`0.8640` in the multi-seed
  table, `0.85534`/`0.84437` in `final_report.md`, and `0.8576`/`0.8441` in
  `optimization_report.md`.
- The prompt's example SMOTE values (`0.8663` and `0.8441`) are both present in
  the repository's surrounding result history, but they refer to different
  protocols/tables; the files do not provide a single canonical experiment
  manifest that explains the distinction.
- `results/best_config.json` says Q-Aug is below SMOTE on its own recorded
  random-split comparison (`delta = -0.00708`, CI includes zero), contradicting
  narrative claims of a general Q-Aug advantage.
- Existing threshold metrics often maximize F1 on the evaluated test labels
  (`04_downstream_classification.py`), which is test leakage. A reported
  `p = 0.0000` is also present in narrative output, which is not an acceptable
  p-value report.
- The existing chronological result is one 80/20 split, not five
  rolling-origin folds. Its reported bootstrap CIs in `final_comparison.csv`
  are visibly malformed for some rows (for example AUPRC CI `[0.0013, 0.0021]`
  for a mean near `0.8044`).
- The global scaler, global feature selection, fixed fraud holdout, post-hoc
  augmentation-ratio search, and reassembler use create opportunities for
  information to cross temporal/fold boundaries. These issues undermine any
  claim that the current tables establish a temporal Q-Aug advantage.

## Consequence for the rigorous run

The new experiment in this directory treats each fold's training data as the
only source for scaling, feature selection, generator training, reassembly,
oversampling, and validation threshold selection. It records failures rather
than dropping them, checkpoints each run, and applies the requested decision
rule only to paired temporal fold-by-seed AUPRC differences.