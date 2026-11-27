# Q-Aug: Compiled Experimental Results & Visual Analysis

**Project:** Q-Aug — Quantum Generative Minority Augmentation for High-Dimensional Imbalanced Credit Card Fraud Detection  
**Dataset:** Credit Card Fraud Detection (`284,807` transactions, `492` frauds, `0.172%` prevalence, `30` features: `Time`, `V1`–`V28`, `Amount`)  
**Core Architecture:** 8-Qubit Variational Quantum Circuit (`AngleEmbedding` + `RY/RZ` + `Ring CNOT`) $\rightarrow$ Classical Post-Processing Decoder $\rightarrow$ Local Manifold $k$-NN Reassembler $\rightarrow$ Downstream Classifiers (`0.00 ms` quantum inference latency).

---

## 1. 30-Dimensional Generative Fidelity & Mode Collapse Avoidance

Evaluated against an unseen holdout set of real fraud transactions (`data/prepared/fraud_fidelity_holdout.csv`, $n=99$) across all 30 features (`results/tables/fidelity_30d_summary.json`):

| Method | Mean KS (30D) $\downarrow$ | KS Pass Rate ($p > 0.05$) | Mean Wasserstein $\downarrow$ | 30D RBF MMD $\downarrow$ | Mean Corr Diff $\downarrow$ | Diversity Ratio $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q-Aug (Proposed)** | `0.1601` | `14/30 (46.7%)` | `0.0225` | `0.3863` | `0.1547` | `0.8459` |
| **Classical GAN** | `0.2190` | `6/30 (20.0%)` | `0.0277` | `0.6167` | `0.2928` | `0.7191` |
| **SMOTE** | `0.0926` | `28/30 (93.3%)` | `0.0122` | `0.0814` | `0.0689` | `0.9381` |

### Manifold Reassembly Paradigm Ablation (`results/ablation_results.csv`)

| Reassembly Paradigm | Mean KS (30D) $\downarrow$ | Mean Wasserstein (30D) $\downarrow$ | 30D MMD $\downarrow$ | Mean Corr Diff (30D) $\downarrow$ | Diversity Ratio $\uparrow$ | 5-Fold CV AUPRC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Manifold $k$-NN ($k=5$)** | `0.1574` | `0.0225` | `0.3763` | `0.1722` | `0.8434` | **`0.8483 ± 0.0270`** |
| **Manifold $k$-NN ($k=8$)** | `0.1678` | `0.0241` | `0.4287` | `0.1894` | `0.8147` | `0.8469 ± 0.0290` |
| **Manifold $k$-NN ($k=12$)** | `0.1746` | `0.0253` | `0.4609` | `0.2024` | `0.7952` | `0.8466 ± 0.0307` |
| **Ridge Residual Bootstrap** | **`0.1297`** | **`0.0182`** | **`0.2714`** | **`0.1174`** | **`0.8977`** | `0.8393 ± 0.0213` |
| **Conditional Gaussian** | `0.1545` | `0.0227` | `0.4051` | `0.1616` | `0.8420` | `0.8336 ± 0.0227` |

![Generative Fidelity & Manifold Reassembly](compiled_figures/01_generative_fidelity_comparison.png)

---

## 2. Downstream Classification Benchmarks (IID & 5-Fold CV)

### A. 5-Fold Stratified Cross-Validation (`results/tables/classifier_5fold_cv_results.csv`)

| Condition | Mean AUPRC ± Std | Mean AUC-ROC ± Std | Mean Best F1 ± Std |
| :--- | :---: | :---: | :---: |
| **Q-Aug (Proposed)** | **`0.8553 ± 0.0217`** | `0.9816 ± 0.0089` | `0.8566 ± 0.0072` |
| **No Augmentation** | `0.8492 ± 0.0170` | **`0.9825 ± 0.0085`** | **`0.8680 ± 0.0103`** |
| **ADASYN** | `0.8451 ± 0.0249` | `0.9797 ± 0.0127` | `0.8631 ± 0.0226` |
| **SMOTE** | `0.8444 ± 0.0160` | `0.9798 ± 0.0106` | `0.8616 ± 0.0124` |
| **Classical GAN** | `0.8417 ± 0.0234` | `0.9806 ± 0.0116` | `0.8597 ± 0.0132` |

### B. Random Stratified IID Test Split (`56,962` transactions, `98` frauds, `results/tables/classifier_benchmark_random_split.csv`)

| Condition | Classifier | AUPRC (95% CI) | AUC-ROC (95% CI) | Best F1 |
| :--- | :--- | :---: | :---: | :---: |
| **No Augmentation** | XGBoost | **`0.8752`** `[0.8065, 0.9295]` | `0.9743` `[0.9510, 0.9934]` | `0.8681` |
| **No Augmentation** | Random Forest | `0.8516` `[0.7656, 0.9259]` | `0.9769` `[0.9564, 0.9934]` | `0.8913` |
| **SMOTE** | XGBoost | `0.8635` `[0.7890, 0.9223]` | `0.9835` `[0.9672, 0.9959]` | `0.8556` |
| **SMOTE** | Random Forest | `0.8660` `[0.7947, 0.9317]` | `0.9797` `[0.9588, 0.9956]` | `0.8889` |
| **ADASYN** | XGBoost | `0.8672` `[0.7938, 0.9266]` | **`0.9840`** `[0.9688, 0.9956]` | `0.8763` |
| **ADASYN** | Random Forest | `0.8689` `[0.7937, 0.9333]` | `0.9755` `[0.9537, 0.9920]` | `0.8936` |
| **Classical GAN** | XGBoost | `0.8742` `[0.8039, 0.9314]` | `0.9831` `[0.9662, 0.9954]` | `0.8783` |
| **Classical GAN** | Random Forest | `0.8676` `[0.7947, 0.9300]` | `0.9724` `[0.9492, 0.9925]` | **`0.9032`** |
| **Q-Aug** | XGBoost | `0.8610` `[0.7872, 0.9190]` | `0.9821` `[0.9600, 0.9964]` | `0.8715` |
| **Q-Aug** | Random Forest | `0.8632` `[0.7868, 0.9317]` | `0.9718` `[0.9461, 0.9914]` | `0.8830` |

![Downstream Classification Benchmarks](compiled_figures/02_downstream_benchmarks_and_cv.png)

---

## 3. Temporal Distribution Shift & 5-Seed Breakthrough Campaign

### A. Chronological Future 20% Test Split (`75` future frauds, `results/tables/downstream_4layer_vs_baselines.csv`)

| Model | Classifier | AUPRC | AUC-ROC | F1-Score | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Q-Aug (2-Layer Baseline)** | XGBoost | **`0.8169`** | **`0.9888`** | `0.8261` | `0.9500` | **`0.7600`** |
| **Q-Aug (4-Layer VQC)** | Random Forest | `0.8102` | `0.9396` | **`0.8507`** | **`0.9661`** | **`0.7600`** |
| **No Augmentation** | XGBoost | `0.7954` | `0.9865` | `0.8296` | `0.9180` | `0.7467` |
| **Q-Aug (4-Layer VQC)** | XGBoost | `0.7883` | `0.9857` | `0.8296` | `0.9333` | `0.7467` |
| **SMOTE Baseline** | XGBoost | `0.7824` | `0.9846` | `0.8148` | `0.8930` | `0.7467` |

### B. 5-Seed Breakthrough Campaign (`results/breakthrough_results.csv`, Seeds: `42, 101, 2024, 777, 999`)

| Configuration | Classifier | Mean IID AUPRC ± Std (Peak) | Mean IID AUC-ROC | Mean OOF F1 | Mean Chrono AUPRC | Mean Chrono AUC-ROC (Peak) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q-AUG-AUPRC`** | Targeted Stacking Ensemble | **`0.8760 ± 0.0024`** (`0.8785`) | **`0.9777`** | **`0.8756`** | `0.8035` | **`0.9909`** (`0.9926`) |
| **`Q-AUG-AUC`** | Targeted AUC Ensemble | `0.8718 ± 0.0033` (`0.8750`) | `0.9764` | `0.8730` | `0.8035` | **`0.9909`** (`0.9926`) |
| **`Q-AUG-F1`** | Targeted F1 OOF Thresholded | **`0.8760 ± 0.0024`** (`0.8785`) | **`0.9777`** | `0.8633` | `0.8035` | **`0.9909`** (`0.9926`) |

![Temporal Shift & Breakthrough Campaign](compiled_figures/03_temporal_shift_and_breakthrough.png)

---

## 4. Strict Fold-Isolated Evaluation (`experiments/rigorous/`)

In `experiments/rigorous/results/results_long.csv`, all preprocessing, mutual-information feature selection, generator training, manifold reassembly, oversampling, and validation thresholding were performed strictly inside each fold (`629` successful runs, `24` failed runs on early small temporal folds where synthetic sample targets were $\le 0$).

| Protocol | Condition | $n$ Runs | Mean AUPRC ± Std | Mean AUC-ROC ± Std | Mean F1 ± Std |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **IID (5×5 CV)** | `borderline_smote` | 50 | **`0.8515 ± 0.0334`** | `0.9808 ± 0.0073` | `0.8486 ± 0.0275` |
| **IID (5×5 CV)** | `no_augmentation` | 50 | **`0.8515 ± 0.0327`** | **`0.9815 ± 0.0067`** | **`0.8542 ± 0.0264`** |
| **IID (5×5 CV)** | `smote` | 50 | `0.8477 ± 0.0289` | `0.9798 ± 0.0089` | `0.8452 ± 0.0271` |
| **IID (5×5 CV)** | `classical_gan` | 50 | `0.8469 ± 0.0315` | `0.9804 ± 0.0083` | `0.8438 ± 0.0277` |
| **IID (5×5 CV)** | `qaug_4layer` | 50 | `0.8463 ± 0.0316` | `0.9807 ± 0.0077` | `0.8432 ± 0.0264` |
| **IID (5×5 CV)** | `product_vqc` | 50 | `0.8462 ± 0.0309` | `0.9811 ± 0.0076` | `0.8441 ± 0.0266` |
| **IID (5×5 CV)** | `qaug_2layer` | 50 | `0.8453 ± 0.0318` | `0.9807 ± 0.0075` | `0.8436 ± 0.0286` |
| **Temporal (5 Blocks)** | `qaug_4layer` | 10 | **`0.8052 ± 0.0885`** | `0.9824 ± 0.0076` | **`0.7665 ± 0.0977`** |
| **Temporal (5 Blocks)** | `qaug_2layer` | 10 | `0.8051 ± 0.0867` | **`0.9832 ± 0.0067`** | `0.7638 ± 0.1040` |
| **Temporal (5 Blocks)** | `product_vqc` | 19 | `0.7720 ± 0.0724` | `0.9807 ± 0.0075` | `0.7120 ± 0.1053` |
| **Temporal (5 Blocks)** | `classical_gan` | 22 | `0.7662 ± 0.0716` | `0.9804 ± 0.0068` | `0.7258 ± 0.0957` |
| **Temporal (5 Blocks)** | `smote` | 26 | `0.7555 ± 0.0971` | `0.9821 ± 0.0094` | `0.7417 ± 0.0989` |
| **Temporal (5 Blocks)** | `no_augmentation` | 20 | `0.7526 ± 0.0893` | `0.9821 ± 0.0087` | `0.7539 ± 0.0714` |

> **Paired Bootstrap Significance (`experiments/rigorous/results/tables/paired_statistics.csv`):**  
> On the temporal protocol ($n=10$ paired folds), `qaug_4layer` beats `smote` (`+0.0207` AUPRC, 95% CI `[+0.0042, +0.0373]`) and `qaug_2layer` beats `smote` (`+0.0206` AUPRC, 95% CI `[+0.0023, +0.0397]`), while differences against `product_vqc` (`[-0.0068, +0.0035]`) and `classical_gan` (`[-0.0061, -0.0006]`) do not establish a uniform temporal win over all three baselines.

![Rigorous Fold-Isolated Evaluation](compiled_figures/04_rigorous_eval_summary.png)

---

## 5. Quantum Ablations, Expressibility & NISQ Noise Robustness

### A. Quantum Circuit Metrics (`results/tables/quantum_circuit_metrics.json`)
- **Ansatz:** 8 Qubits, 2 Layers (`AngleEmbedding` + `RY/RZ` + `Ring-CNOT`)
- **Expressibility (KL Divergence vs Haar):** `0.0264` (`JS Divergence = 0.0039`)
- **Meyer-Wallach Entanglement Measure:** `0.6780`

### B. Feature Maps & Depth Scaling (`results/tables/ablation_feature_maps_and_depth.csv`)
- **Best Configuration:** `Angle-Y Only (4 Layers)` achieved the lowest composite fidelity error (`0.2448`, Mean KS `0.1149`, Corr Diff `0.0747`) compared to the 2-layer baseline (`0.3440`).
- **Best 2-Layer Map:** `Angle-Y + ZZ Feature Map (2 Layers)` achieved `0.2907` composite error (Corr Diff `0.0705`).

### C. Augmentation Ratio & NISQ Noise (`augmentation_ratio_ablation.csv` & `noise_simulation_results.csv`)
- **Augmentation Ratio:** `100%` synthetic fraud ratio (`394` synthetic + `394` real) peaked at `0.8576` 5-fold CV AUPRC.
- **NISQ Depolarizing Noise:** Across `0.0%` to `5.0%` gate error, Mean KS remained stable (`0.1202` at `0.0%` vs `0.1272` at `5.0%`) and RBF MMD stayed within `0.1607–0.1753`.

![Quantum Ablations & NISQ Noise](compiled_figures/05_quantum_ablations_and_noise.png)

---

## 6. Classifier Tuning & OOF Stacking Ensemble (`results/optimization_results.csv`)

| Model (Phase 4) | OOF 5-Fold AUPRC | OOF AUC-ROC | Test AUPRC | Test AUC-ROC | Test F1 (at OOF $\tau$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q-Aug Stacking Ensemble** | **`0.8608`** | **`0.9835`** | `0.8634` | `0.9783` | `0.8663` |
| **XGBoost Tuned** | `0.8567` | `0.9832` | `0.8518` | `0.9804` | `0.8757` |
| **XGBoost Reference** | `0.8528` | `0.9816` | **`0.8647`** | **`0.9834`** | `0.8667` |
| **LightGBM Tuned** | `0.8527` | `0.9814` | `0.8597` | `0.9800` | `0.8352` |
| **RandomForest Tuned** | `0.8505` | `0.9762` | `0.8596` | `0.9719` | `0.8475` |
| **ExtraTrees Tuned** | `0.8457` | `0.9797` | `0.8608` | `0.9745` | **`0.8804`** |

![Classifier Tuning & Ensemble](compiled_figures/06_classifier_tuning_and_ensemble.png)
