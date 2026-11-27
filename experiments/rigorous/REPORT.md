# Rigorous Q-Aug Evaluation

Pilot: `False`. Git hash: `a23a6e360b67abf0a75b5982e67df5c8c64000a0`.

## Protocol

All preprocessing, mutual-information feature selection, fraud generator training, manifold reassembly, oversampling, and validation threshold selection are performed inside each fold. The outer test fold is not used for fitting or threshold selection. AUPRC is primary.

## Temporal fold fraud counts

{
  "temporal": {
    "initial_train_rows": 113922,
    "test_fraud_counts": {
      "temporal_1": 51,
      "temporal_2": 50,
      "temporal_3": 50,
      "temporal_4": 50,
      "temporal_5": 50
    },
    "resized_or_merged_due_to_lt30_frauds": false,
    "number_of_temporal_folds": 5,
    "construction": "initial chronological 40% origin; remaining fraud events partitioned into five chronological test blocks"
  },
  "iid": [
    {
      "fold": "iid_repeat_1_fold_1",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_1_fold_2",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_1_fold_3",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_1_fold_4",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_1_fold_5",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_2_fold_1",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_2_fold_2",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_2_fold_3",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_2_fold_4",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_2_fold_5",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_3_fold_1",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_3_fold_2",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_3_fold_3",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_3_fold_4",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_3_fold_5",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_4_fold_1",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_4_fold_2",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_4_fold_3",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_4_fold_4",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_4_fold_5",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_5_fold_1",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_5_fold_2",
      "train_fraud": 393,
      "test_fraud": 99
    },
    {
      "fold": "iid_repeat_5_fold_3",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_5_fold_4",
      "train_fraud": 394,
      "test_fraud": 98
    },
    {
      "fold": "iid_repeat_5_fold_5",
      "train_fraud": 394,
      "test_fraud": 98
    }
  ]
}

## Decision rule

Q-Aug wins temporally only when all three paired bootstrap 95% CIs (against SMOTE, matched classical GAN, and product-state VQC) exclude zero. The result is:
- qaug_2layer: DO NOT CLAIM A WIN; CI-excluding-zero status: {'smote': True, 'classical_gan': False, 'product_vqc': False}.
- qaug_4layer: DO NOT CLAIM A WIN; CI-excluding-zero status: {'smote': True, 'classical_gan': True, 'product_vqc': False}.

## Failures

Failed runs: `24`.

protocol,fold,seed,condition,status,error,train_rows,test_rows,train_fraud,validation_fraud,test_fraud,synthetic_count,generator_runtime_s,runtime_s,selected_features,vqc_generator_parameters,matched_mlp_hidden,matched_mlp_generator_parameters,auprc,auc_roc,recall_at_fixed_precision,f1,threshold,mmd,mean_ks,max_ks,correlation_error,nearest_training_fraud_distance,pairwise_diversity
temporal,temporal_1,42,smote,failed,"ValueError: With over-sampling methods, the number of samples in a class should be greater or equal to the original number of samples. Originally, there is 193 samples and 0 samples are asked.",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,smote,failed,"ValueError: With over-sampling methods, the number of samples in a class should be greater or equal to the original number of samples. Originally, there is 193 samples and 0 samples are asked.",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,borderline_smote,failed,"ValueError: With over-sampling methods, the number of samples in a class should be greater or equal to the original number of samples. Originally, there is 193 samples and 0 samples are asked.",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,borderline_smote,failed,"ValueError: With over-sampling methods, the number of samples in a class should be greater or equal to the original number of samples. Originally, there is 193 samples and 0 samples are asked.",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,adasyn,failed,"ValueError: With over-sampling methods, the number of samples in a class should be greater or equal to the original number of samples. Originally, there is 193 samples and 0 samples are asked.",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,adasyn,failed,"ValueError: With over-sampling methods, the number of samples in a class should be greater or equal to the original number of samples. Originally, there is 193 samples and 0 samples are asked.",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,classical_gan,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,classical_gan,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,classical_gan,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,product_vqc,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,product_vqc,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,qaug_2layer,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,qaug_2layer,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,42,qaug_4layer,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_1,101,qaug_4layer,failed,"RuntimeError: Trying to create tensor with negative dimension -193: [-193, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,42,classical_gan,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,101,classical_gan,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,42,product_vqc,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,101,product_vqc,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,42,qaug_2layer,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,101,qaug_2layer,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,42,qaug_4layer,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_2,101,qaug_4layer,failed,"RuntimeError: Trying to create tensor with negative dimension -234: [-234, 8]",,,,,,,,,,,,,,,,,,,,,,,
temporal,temporal_3,42,classical_gan,failed,"RuntimeError: Trying to create tensor with negative dimension -274: [-274, 8]",,,,,,,,,,,,,,,,,,,,,,,


## Caveats

The raw dataset path, commit hash, exact configuration, fold counts, long-form checkpoint, summary tables, and statistical comparisons are recorded under `experiments/rigorous/results/`. No failed run is removed from the long-form file. A negative or incomplete result is not interpreted as evidence of quantum advantage.