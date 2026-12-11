# privacy-hdt-wesad

Code and analysis scripts for my study of privacy granularity in federated learning
on wearable physiological data, *"Privacy granularity in federated edge learning: a
matched-configuration analysis of utility, fairness, and empirical-privacy
trade-offs on physiological signals"* (Owais Hakeem, Ulster University; under
review). The same training code is pinned inside
[privacy-hdt-twin](https://github.com/OwaisHakeem/privacy-hdt-twin), which builds on
this work.

The WESAD dataset itself is not included (see Data below).

## What the study does

On WESAD, the pipeline keeps the model, the data partition and the evaluation
protocol fixed and changes one thing at a time:

1. Centralised training (pooled-data baseline)
2. Federated averaging (FedAvg)
3. Participant-level (user-level) differential privacy, using DP-FedAvg
4. Sample-level (window-level) differential privacy, using DP-SGD with Opacus

It then runs a membership-inference attack against both private settings. The aim
is to separate three things that a single privacy-utility number mixes together:
where federation costs accuracy, where privacy costs accuracy, and how far the
formal privacy budget overstates the risk measured in practice.

## Quick start

```bash
git clone https://github.com/OwaisHakeem/privacy-hdt-wesad.git
cd privacy-hdt-wesad
pip install -r requirements.txt
python -m pytest tests
```

Put WESAD in `data/raw/WESAD`, build the features and splits with
`scripts/01_build_dataset.py` and `scripts/02_create_splits.py`, and then run any
later stage, for example `scripts/05_fedavg_baseline.py`. Each script explains its
inputs and outputs at the top and reads its settings from `configs/`.

## Requirements

The reported results were produced with Python 3.11, PyTorch 2.11.0 (CUDA 12.8),
Opacus 1.6.0, NumPy, scikit-learn and matplotlib (see `requirements.txt`), on a
single NVIDIA GeForce RTX 4080 SUPER GPU. A CPU also works, but more slowly.

## Data

Download WESAD from its authors:

P. Schmidt, A. Reiss, R. Dürichen, C. Marberger and K. Van Laerhoven, *Introducing
WESAD, a multimodal dataset for wearable stress and affect detection*, ICMI 2018.
DOI: [10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)

The split files in `data/processed/splits/` are tracked because they define the
protocol. They contain subject identifiers and window indices only.

## Pipeline

The scripts are numbered in the order they run.

| Stage | Script | Output |
|---|---|---|
| Build dataset | `scripts/01_build_dataset.py` | Windowed features (10 s windows) |
| Create splits | `scripts/02_create_splits.py` | Leave-one-subject-out folds |
| Centralised baseline | `scripts/03_centralised_baseline.py` | Stage A |
| Local-only baseline | `scripts/04_local_only_baseline.py` | Stage A |
| FedAvg baseline | `scripts/05_fedavg_baseline.py` | Stage B |
| Epoch sweep analysis | `scripts/05b_epoch_sweep_analysis.py` | Stage B |
| Participant-level DP sweep | `scripts/06_dp_fedavg_sweep.py` | Stage C |
| Attack splits | `scripts/07a_build_attack_splits.py` | Stage D |
| Membership inference | `scripts/07_membership_inference.py` | Stage D |
| Sample-level DP sweep | `scripts/08_dp_sample_sweep.py` | Stage C-prime |
| Clipping diagnosis | `scripts/08a_diagnose_clipping.py` | Stage C-prime |

The shared code is in `src/` (data handling, model, federated training, the two
privacy mechanisms, metrics and the attack). The tests in `tests/` check the
protocol: no label or metadata leaks into the features, the folds are disjoint,
and normalisation uses no information from other subjects.

## Reproducibility

Every condition is run over 15 leave-one-subject-out folds and 5 fixed seeds. The
privacy accountant is checked by a self-test before a result is accepted. The figure
scripts in `paper_figures/` read their values from the stored result files, so each
plotted number can be traced to a run.

## Citation and licence

Please cite this repository with the "Cite this repository" button on GitHub
(`CITATION.cff`). I will add the paper reference once it is published. The code is
released under the MIT licence; WESAD remains under its own terms of use.

## Contact

Owais Hakeem, School of Computing, Ulster University, Belfast, UK
(hakeem-o@ulster.ac.uk, ORCID [0000-0003-4986-1971](https://orcid.org/0000-0003-4986-1971)).
