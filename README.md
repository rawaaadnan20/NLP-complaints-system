# Parallel Hyperparameter Optimization for an Arabic Complaint Classifier

ARTI 503 Parallel Architecture and Programming, Term 1 2026-2027
Imam Abdulrahman Bin Faisal University, CCSIT
Instructor: Dr. Rabab Alkhalifa
Group 9AF2 (leader: Maryam Alghamdi)

This repository measures how much parallel execution shortens the hyperparameter search of an Arabic restaurant-complaint classifier. It compares a sequential search over 8 configurations with a parallel version, and studies the race conditions that appear when workers share results.

## Credit

The classifier code in `src/` is the open-source **NLP-complaints-system** by Feras Madkhali and Lana Albogami (MIT licence):
https://github.com/FerasMad/NLP-complaints-system

It was not written by our group. We reuse `train_one()` from `src/run_bakeoff.py` without changing it, and add only the files listed below.

## Our files

| File | Stage | Purpose |
|---|---|---|
| `make_synthetic_data.py` | Stage 1 | Generates a seeded synthetic dataset (6,000 train / 1,000 validation rows, 8 categories), because the real data are not in the public repository |
| `benchmark_sequential.py` | Stage 1 | Sequential benchmark: runs the configurations one after another and times training and testing only |
| `PCA_Code.py` | Assignment 2 | Race-condition experiments (shared counter and best score, shared results CSV, shared output folders) with lock, synchronized value, reduction and unique-folder versions |
| `benchmark_parallel.py` | Stage 3 | Parallel benchmark (to be added) |

## Hyperparameter grid

| # | Model | Learning rate | Batch size |
|---|---|---|---|
| 1 | CAMeLBERT-mix | 2e-5 | 16 |
| 2 | CAMeLBERT-mix | 3e-5 | 16 |
| 3 | CAMeLBERT-mix | 2e-5 | 32 |
| 4 | CAMeLBERT-mix | 3e-5 | 32 |
| 5 | MARBERT | 2e-5 | 16 |
| 6 | MARBERT | 3e-5 | 16 |
| 7 | AraBERTv02 | 2e-5 | 16 |
| 8 | AraBERTv02 | 3e-5 | 16 |

## How to run

Run everything from the repository root (next to the `src` folder).

```bash
pip install psutil torch transformers datasets scikit-learn pandas numpy accelerate matplotlib

# 1. create the synthetic data
python make_synthetic_data.py

# 2. sequential benchmark (writes results_<name>.json)
python benchmark_sequential.py <your-name>

# 3. race-condition experiments (writes results_race_<name>.json and scaling_<name>.png)
python PCA_Code.py <your-name>
```

## Notes

- The benchmark data are synthetic, so the timings describe the computational cost of the pipeline, not model accuracy.
- `PCA_Code.py` uses a lightweight CPU-bound stand-in instead of BERT training; its timings describe synchronization behaviour only.

## Team

Fadak Alqassab, Najaf Alsabia, Hawra Al-Yousif, Rawaa AlHassoon, Batool Aldauwagh, Nout Alswayel, Sarah Alamoudi, Kawthar Althunayan, Maryam Alghamdi, Aalya Almusabeh
