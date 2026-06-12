# Channel Estimation Project

This project evaluates deep-learning-based channel estimation for a 64 x 64 complex channel grid represented by two real-valued channels: real and imaginary components.

## Model

The current best confirmed model is the baseline hybrid estimator:

- multi-scale convolutional feature extraction
- residual refinement blocks
- squeeze-and-excitation channel attention
- transformer attention for non-local channel structure

Model file:

```text
models/baseline_model.py
```

## Training

```powershell
python train_baseline.py
```

After the baseline checkpoint exists, train the novelty model with dual-domain fine-tuning:

```powershell
py train_dual_domain_finetune.py
```

This starts from:

```text
results/baseline/baseline_best_model.keras
```

and saves the best validation model to:

```text
results/dual_domain_finetuned/dual_domain_best_model.keras
```

The loss is:

```text
Dual-Domain Loss = spatial NMSE + alpha * FFT-domain NMSE
```

Useful settings:

```powershell
$env:DUAL_DOMAIN_ALPHA="0.15"
$env:WARMUP_EPOCHS="3"
$env:EPOCHS="20"
$env:TRAIN_BASE="1"
py train_dual_domain_finetune.py
```

Useful quick-run settings:

```powershell
$env:EPOCHS="5"
$env:STEPS_PER_EPOCH="100"
$env:VALIDATION_STEPS="30"
$env:SAVE_DIR="results/baseline_quick"
python train_baseline.py
```

## Evaluation

```powershell
python evaluate.py
```

The evaluation compares:

- LS estimate
- diagonal Wiener shrinkage classical baseline
- CNN model
- residual CNN model
- transformer model
- hybrid deep baseline model
- dual-domain fine-tuned model

Outputs are saved under:

```text
results/evaluation
```

Important paper artifacts:

- `nmse_vs_snr.csv`
- `paper_nmse_table.md`
- `paper_nmse_table.tex`
- `paper_ablation_30db_table.md`
- `paper_ablation_30db_table.tex`
- `paper_inference_time_table.md`
- `paper_inference_time_table.tex`
- `paper_parameter_count_table.md`
- `paper_parameter_count_table.tex`
- `fig_nmse_vs_snr.png`
- `fig_example_reconstruction_0db.png`
- `fig_example_reconstruction_15db.png`
- `fig_example_reconstruction_30db.png`
- `model_complexity.csv`
## Dataset

This work uses the DeepMIMO dataset generated from the O1_3.5_V3 scenario.

Dataset source:
https://www.deepmimo.net/

Scenario:

* O1_3.5_V3

The processed dataset file `H_filtered.npy` is not included in this repository because it is derived from the publicly available DeepMIMO dataset and exceeds GitHub file size limits.

To reproduce the experiments:

1. Download the O1_3.5_V3 scenario from DeepMIMO.
2. Run the dataset preprocessing script.
3. Place the generated `H_filtered.npy` file inside the `dataset/` directory.
