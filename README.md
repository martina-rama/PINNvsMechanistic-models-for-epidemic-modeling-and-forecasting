# PINN vs Mechanistic models for epidemic forecasting

Code and data for the paper comparing a Physics-Informed Neural Network (PINN) with a classical Mechanistic model (calibrated via ABC-SMC) for epidemic forecasting, under a deliberately minimal shared setting.

Martina Rama, Yuhan Li, Bruno Lepri, Nicola Perra, and Michele Tizzoni, *A systematic comparison of physics-informed neural networks and mechanistic models for epidemic modeling and forecasting*. Preprint version (2026): [arXiv:2611.18389](https://arxiv.org/abs/2611.18389)

## The two models

- **PINN**: implemented in this repository (`src/pinnvsmech/`), with MCMC inference and rolling-window forecasting.
- **Mechanistic**: implemented in a separate repository, [https://github.com/Jadecoool/Comparing-physics-informed-neural-networks-and-mechanistic-models-for-epidemic-forecasting](link). This repository contains only its results, then converted to the same format as the PINN results (`precomputed/`), so that the two models can be compared.

## Repository structure

| Folder | Content |
|---|---|
| `data/` | Input data: synthetic scenarios, PINN training set, real epidemiological data (see `data/README.md`) |
| `src/pinnvsmech/` | Python package, one subpackage per step of the pipeline (see `src/pinnvsmech/README.md`) |
| `notebooks/` | The pipeline, one notebook per step, numbered in order (see `notebooks/README.md`) |
| `precomputed/` | Ready-to-use files: pretrained PINN, baselines, posteriors and forecasts of both models (see `precomputed/README.md`) |
| `outputs/` | Where new runs write their results (ignored by git) |
| `figures/`, `tables/` | Figures and tables written by the notebooks, by type (`parameters`, `forecasts`) and case |

## Reproducing the results

**1. Without rerunning anything.** `precomputed/` contains the pretrained network, the baselines, and the posteriors and forecasts of the PINN (best seed) and of the Mechanistic model used in the paper. Notebooks 07, 08 and 09 load them directly and regenerate the figures and the tables (`SOURCE = "precomputed"`, the default).

**2. From scratch (PINN).** Run the notebooks in order: 01 synthetic data, 02 PINN training, 03 MCMC parameter estimation (one or 100 seeds), 04 PINN forecasts, 06 to implement the baseline, 10 to obtain the best seed of the PINN results; then 07–09 with `SOURCE = "outputs"` to compare the parameter estimate and the forecasts of the two models. New results go to `outputs/`, so the files in `precomputed/` are never overwritten. The Mechanistic results can only be regenerated with the Mechanistic repository; notebook 05 converts them to the format used here.

## Installation

After cloning the repository with 

`git clone https://github.com/martina-rama/PINNvsMechanistic-models-for-epidemic-modeling-and-forecasting.git`, 

install the required packages:

`pip install -r /content/PINNvsMechanistic-models-for-epidemic-modeling-and-forecasting/requirements.txt`.

Then install the `pinnvsmech` package in editable mode, from the repository root, so that the notebooks can import it:

`pip install -e .`

If you work in a virtual environment, use the Python of that environment, e.g. `python -m pip install -e .`. The installation has to be done once per environment.