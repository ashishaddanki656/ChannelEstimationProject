# Conference Paper Checklist

## Must-Have Experiments

- Report NMSE versus SNR for 0, 5, 10, 15, 20, 25, and 30 dB.
- Compare against LS and diagonal Wiener shrinkage. Use "LMMSE" only if a full channel covariance LMMSE baseline is implemented.
- Use a fixed train/test split and report the random seed.
- Report model parameter count.
- Include qualitative reconstruction examples at low, medium, and high SNR.
- Include 95 percent confidence intervals or standard deviations for NMSE.

## Paper Story

Suggested title direction:

```text
Hybrid CNN-Transformer Channel Estimation for MIMO-OFDM Systems under Dynamic SNR Conditions
```

Core claim:

```text
The hybrid architecture improves channel reconstruction over classical LS estimation and provides robust NMSE performance across dynamic SNR conditions.
```

Be careful not to claim improvement over a method unless `evaluate.py` confirms it in `results/evaluation/nmse_vs_snr.csv`.

## Next Improvements

- Add runtime inference latency per sample.
- Add ablation experiments: without SE, without transformer, without multi-scale convolution.
- Add comparison against a small plain CNN model.
- Write a short methodology section describing dataset, QPSK pilots, AWGN, LS input generation, and NMSE metric.
- Prepare paper figures from `results/evaluation`.
