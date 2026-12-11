# privacy-hdt-wesad

**Privacy granularity in federated learning on wearable physiological data (WESAD).**
Reproducible code for comparing centralised training, federated averaging (FedAvg),
participant-level and sample-level differential privacy, and membership-inference
attacks, on the WESAD stress and affect dataset.

This repository accompanies the manuscript *"Privacy granularity in federated edge
learning: a matched-configuration analysis of utility, fairness, and
empirical-privacy trade-offs on physiological signals"* (O. Hakeem, Ulster
University; under review). It also provides the pinned federated training code used
by [privacy-hdt-twin](https://github.com/OwaisHakeem/privacy-hdt-twin).

**Keywords:** federated learning, differential privacy, DP-FedAvg, DP-SGD, Opacus,
membership inference, wearable sensing, physiological signals, stress detection,
WESAD, leave-one-subject-out evaluation, privacy-utility trade-off, fairness.

## What the study does

The pipeline holds the model, the data partition and the evaluation protocol fixed,
and changes one component at a time:

1. Centralised training (pooled-data baseline)
2. Federated averaging (FedAvg)
3. Participant-level (user-level) differential privacy, DP-FedAvg
4. Sample-level (window-level) differential privacy, DP-SGD with Opacus

It then runs a membership-inference attack against both private mechanisms. This
separates three effects that a single privacy-utility number hides: where
federation costs accuracy, where privacy costs accuracy, and how far the formal
privacy budget overstates the risk that is measured empirically.

## Use it for

- A baseline for differentially private federated learning on wearable data
- Comparing user-level and sample-level privacy under one matched configuration
- Leakage-free leave-one-subject-out (LOSO) splits for WESAD
- Per-class (fairness) analysis of the privacy cost, beyond macro-averaged scores
- Low false-positive-rate evaluation of membership inference

## Quick start

```bash
git clone https://github.com/OwaisHakeem/privacy-hdt-wesad.git
cd privacy-hdt-wesad
pip install -r requirements.txt

# 1. Download WESAD (see Data) into data/raw/WESAD, then:
python scripts/01_build_dataset.py
python scripts/02_create_splits.py

# 2. Run any stage, for example the FedAvg baseline:
python scripts/05_fedavg_baseline.py

# 3. Check the protocol (feature leakage, LOSO splits, normalisation):
python -m pytest tests
```

Each script describes its inputs and outputs at the top, and reads its settings from
`configs/`.

## Requirements

Tested with:

- Python 3.11
- PyTorch 2.11.0 (CUDA 12.8)
- Opacus 1.6.0
- NumPy, scikit-learn, matplotlib (see `requirements.txt`)
- One NVIDIA GeForce RTX 4080 SUPER GPU (a CPU also works, more slowly)

## Data

WESAD is **not** redistributed here. Download it from its authors and place it in
`data/raw/WESAD`:

- P. Schmidt, A. Reiss, R. Dürichen, C. Marberger and K. Van Laerhoven,
  *Introducing WESAD, a multimodal dataset for wearable stress and affect
  detection*, ICMI 2018. DOI:
  [10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)

The split manifests in `data/processed/splits/` are tracked, because they define
the protocol. They hold subject identifiers and window indices only, with no signal
values.

## Pipeline

Scripts are numbered in run order.

| Stage | Script | Output |
|---|---|---|
| Build dataset | `scripts/01_build_dataset.py` | Windowed features (10 s windows) |
| Create splits | `scripts/02_create_splits.py` | Leakage-free LOSO folds |
| Centralised baseline | `scripts/03_centralised_baseline.py` | Stage A |
| Local-only baseline | `scripts/04_local_only_baseline.py` | Stage A |
| FedAvg baseline | `scripts/05_fedavg_baseline.py` | Stage B |
| Epoch sweep analysis | `scripts/05b_epoch_sweep_analysis.py` | Stage B |
| Participant-level DP sweep | `scripts/06_dp_fedavg_sweep.py` | Stage C |
| Attack splits | `scripts/07a_build_attack_splits.py` | Stage D |
| Membership inference | `scripts/07_membership_inference.py` | Stage D |
| Sample-level DP sweep | `scripts/08_dp_sample_sweep.py` | Stage C-prime |
| Clipping diagnosis | `scripts/08a_diagnose_clipping.py` | Stage C-prime |

## Repository layout

```
configs/        experiment settings (model, splits, FedAvg, DP, attack)
scripts/        numbered pipeline stages
src/            library: data, model, federated training, DP mechanisms,
                metrics, attacks
paper_figures/  figure scripts; values are read from the result files
tests/          protocol tests (feature leakage, LOSO splits, normalisation)
```

## Reproducibility

- Every condition runs under fixed random seeds: 15 LOSO folds x 5 seeds.
- The privacy accountant is checked by a self-test before any result is accepted.
- Figures read their values from the stored result files, so every plotted number
  traces back to a run rather than to a transcribed value.

## Citation

If you use this code, please cite it with the "Cite this repository" button
(`CITATION.cff`). The paper reference will be added on publication.

## Licence

Code: MIT (see `LICENSE`). WESAD remains under its own terms of use.

## Contact

Owais Hakeem, School of Computing, Ulster University, Belfast, UK.
hakeem-o@ulster.ac.uk · ORCID [0000-0003-4986-1971](https://orcid.org/0000-0003-4986-1971)
