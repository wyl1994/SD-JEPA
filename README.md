# SD-JEPA

Official implementation of **SD-JEPA: A Self-Supervised Framework for Seizure Onset Zone Localization by Integrating Latent and Spectral-Delta Prediction**.

## Overview

SD-JEPA is a lightweight, montage-agnostic self-supervised framework for contact-level seizure onset zone (SOZ) localization from intracranial EEG (SEEG / ECoG):

- **Stage 1 — Dual-Head SSL Pretraining (`pretrain.py`, `model.py`)**: A single-channel student encoder (`PatchCNN64` + `CausalTCN64`, 118,720 deployed parameters) jointly predicts (i) future latent representations from a stop-gradient EMA teacher across gaps $\Delta t \in \{0, 1, 2, 4, 8, 12\}$ s and (ii) future six-band relative log-power spectral changes ($\Delta\log\text{-PSD}$, $\lambda = 0.10$).
- **Stage 2 — Frozen SOZ Localization (`localize.py`)**: After pretraining, the EMA teacher and both predictive heads are discarded. The frozen encoder slides a 3-s window (0.5-s stride, 115 states) across each 60-s clip, applies four-phase mean pooling (256-D), and scores contacts with a patient-isolated, inverse patient-by-class weighted RBF-SVM.

## Files

| File | Description |
| :--- | :--- |
| `model.py` | `PatchCNN64`, `CausalTCN64`, `SDJEPAEncoder`, Fourier gap embedding, six-band $\Delta\log\text{-PSD}$ & `SpectralDeltaHead`, VICReg + Smooth-$\ell_1$ losses, EMA teacher |
| `preprocessing.py` | Causal 0.5–100 Hz 4th-order Butterworth bandpass, 60-Hz notch, 256 Hz resampling, CAR, shaft-aligned local gradient, pre-anchor 10-s median/MAD normalization, and 120 × 128 patching |
| `sampling.py` | Deterministic multi-horizon temporal sampling (0% context–future overlap) and unlabeled 8,192-pair spectral normalizer |
| `pretrain.py` | Stage 1 pretraining (25 epochs, AdamW `lr=1e-4`, linear EMA `0.99 → 0.999`; supports full-corpus and `--disjoint-3fold`) |
| `localize.py` | Stage 2 frozen 4-phase 256-D readout, patient-grouped 5-fold inner CV RBF-SVM, outer LOPO, `TrainSens80` fixed thresholds, and zero-shot external evaluation |

## Requirements

```bash
pip install -r requirements.txt
```

Optional: RAPIDS `cuML` + `CuPy` can be installed for GPU-accelerated RBF-SVM (`--backend cuml`); otherwise `localize.py` automatically uses `scikit-learn` CPU `SVC`.

## Datasets

Experiments use two publicly available, de-identified OpenNeuro BIDS datasets:
- **HUP iEEG Epilepsy Dataset**: [OpenNeuro `ds004100`](https://openneuro.org/datasets/ds004100)
- **Epilepsy-iEEG-Multicenter-Dataset**: [OpenNeuro `ds003029`](https://openneuro.org/datasets/ds003029)

Preprocess raw recordings into 60-s patched arrays `[N, 120, 128]` using `preprocessing.preprocess_ieeg_clip`.

## Usage

### 1. Stage 1: Self-Supervised Pretraining

```bash
# Full-corpus pretraining (repeat for seeds 13, 37, 73)
python pretrain.py --waves data/hup_ssl_waves.npy --output-dir outputs/sd_jepa --seed 13

# Strictly patient-disjoint 3-fold pretraining
python pretrain.py --waves data/hup_ssl_waves.npy \
    --ssl-manifest data/hup_ssl_manifest.csv \
    --labeled-manifest data/hup_soz_manifest.csv \
    --disjoint-3fold --output-dir outputs/disjoint_sd_jepa --seed 13
```

### 2. Stage 2: Frozen SOZ Localization (LOPO & Zero-Shot External)

```bash
python localize.py \
    --checkpoint outputs/sd_jepa/seed_13/deployed_encoder.pt \
    --waves data/hup_soz_waves.npy \
    --manifest data/hup_soz_manifest.csv \
    --external-waves data/ds003029_waves.npy \
    --external-manifest data/ds003029_manifest.csv \
    --output-dir outputs/eval/seed_13 --seed 13
```

## License

MIT License. See [LICENSE](LICENSE).
