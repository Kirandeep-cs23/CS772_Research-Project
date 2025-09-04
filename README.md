Got it 👍 Here’s the clean README content without emojis, formatted so you can copy–paste directly:

---

# Bayesian Heteroscedastic Regression with Deep Neural Networks

Implementation and benchmarking of multiple Bayesian posterior approximation methods for heteroscedastic regression, inspired by the [seed paper](https://openreview.net/pdf?id=A6EquH0enk).
This work was carried out as part of **CS772: Probabilistic Machine Learning (IIT Kanpur)**.

---

## Project Overview

* Implemented and compared seven posterior approximation methods:

  * Laplace (Natural NLL)
  * Mean-field Variational Inference (MFVI)
  * Black-box Variational Inference (BBVI)
  * Amortized Variational Inference (AVI)
  * Monte Carlo Dropout (MC-Dropout)
  * Stochastic Gradient Langevin Dynamics (SGLD)
  * Faithful Heteroscedastic Regression

* Benchmarked all methods on eight UCI regression datasets (Boston Housing, Concrete, Energy, Kin8nm, Naval, Power Plant, Wine Red, Yacht).

* Evaluated models using Test Negative Log-Likelihood (NLL) and Mean Squared Error (MSE) under a consistent training setup.

---

## Setup

For experiments, we used:

* Python 3.9
* PyTorch 1.12.1

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e dependencies/laplace
pip install -e dependencies/asdl
pip install -e .
```

Dependencies include modified versions of [`laplace-torch`](https://github.com/aleximmer/Laplace) and [`asdl`](https://github.com/kazukiosawa/asdl).

---

## Implementation Details

* Extended laplace-torch to support natural heteroscedastic Gaussian likelihoods.
* Used asdl for Fisher/GGN curvature approximations.
* Core models are implemented in `hetreg/models.py`.

---

## Running Experiments

Example:

```bash
python run_mcdropout.py
python run_mean_field_vi.py
```

Logs are generated in `logs/` or optionally on Weights & Biases (wandb).

---

## Results (Sample)

Example output for MC-Dropout on UCI datasets:

```
Final test performance: MSE=0.058, LogLik=-2.752 (Boston Housing)
Final test performance: MSE=0.071, LogLik=-2.730 (Concrete)
...
```

Full experiment results are available in the report.

---

## My Contribution

This was a group project (4 members).
My specific contributions were:

* Implemented Black-box Variational Inference (BBVI) and Amortized Variational Inference (AVI).
* Applied the reparameterization trick for efficient gradient estimation.
* Conducted experiments and integrated methods into the benchmarking pipeline.

---

## Future Work

* Explore preconditioned SGLD (pSGLD) and Hamiltonian Monte Carlo (HMC).
* Extend benchmarks beyond UCI to larger datasets (e.g., MNIST, CRISPR).
* Experiment with non-Gaussian likelihoods (Poisson, Student-t, Gamma).

---

## References

* Immer et al. Effective Bayesian Heteroscedastic Regression with Deep Neural Networks (NeurIPS 2023).
* Stirn et al. Faithful Heteroscedastic Regression with Neural Networks (AISTATS 2022).
* Additional references in the project report (report.pdf).

---

Do you want me to also draft a **shorter recruiter-friendly README** (like half this length, with only highlights and your contributions) for when people just skim your GitHub?
