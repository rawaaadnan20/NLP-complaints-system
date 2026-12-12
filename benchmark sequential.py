"""
ARTI 503 - Stage 1: sequential benchmark of the hyperparameter search.

Every team member runs THIS file on their own machine and sends back the
generated results_<name>.json (and the hardware block it prints).

Put this file in the repo ROOT (next to the `src` folder), then run:
    py benchmark_sequential.py Noot

WHAT IS TIMED (agreed with the group)
  one configuration = TRAINING (trainer.train) + TESTING (trainer.predict) only
  total sequential time = sum of that over all configurations, run one after another

WHAT IS NOT TIMED:
  preprocessing (reading the CSV, subsampling, tokenising), loading the model,
  saving the model, imports, downloading model weights.
  The time of these steps is still stored in the JSON ("preprocess_other_s")
  for transparency, but it is NOT part of seconds / total_s.

Only the two TODO functions (and the small connection block above them)
were changed compared to the template, so everyone measures the same thing.
"""
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import psutil          # pip install psutil
import torch

# ------------------------------------------------------------------ settings
MEMBER = sys.argv[1] if len(sys.argv) > 1 else "member"
REPEATS = 2                      # repeat the whole run to avoid one unstable run
N_CONFIGS_LIST = [2, 4, 8]       # problem size 1: number of configurations
TRAIN_FRACTIONS = [0.05, 0.10]   # problem size 2: share of the training set
EPOCHS = 1                       # keep small so every laptop can finish
SEED = 42

# The hyperparameter grid (same for everybody). First N configs are used.
GRID = [
    {"model": "CAMeLBERT-mix", "lr": 2e-5, "batch_size": 16},
    {"model": "CAMeLBERT-mix", "lr": 3e-5, "batch_size": 16},
    {"model": "CAMeLBERT-mix", "lr": 2e-5, "batch_size": 32},
    {"model": "CAMeLBERT-mix", "lr": 3e-5, "batch_size": 32},
    {"model": "MARBERT",       "lr": 2e-5, "batch_size": 16},
    {"model": "MARBERT",       "lr": 3e-5, "batch_size": 16},
    {"model": "AraBERTv02",    "lr": 2e-5, "batch_size": 16},
    {"model": "AraBERTv02",    "lr": 3e-5, "batch_size": 16},
]


# ------------------------------------------------ connection to the repo code
# We reuse train_one() from src/run_bakeoff.py WITHOUT editing it.
# Importing it is "setup" (not timed).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import run_bakeoff as rb  # noqa: E402

import pandas as pd  # noqa: E402

# Names in GRID -> keys in run_bakeoff.MODELS
MODEL_KEYS = {
    "CAMeLBERT-mix": "camelbert-mix",
    "MARBERT": "marbert",
    "AraBERTv02": "arabertv02",
}
DOMINANT_CAP = 8000      # default value used by run_bakeoff.py
LABEL_SMOOTHING = 0.0    # default value used by run_bakeoff.py

# train_one() calls load_data() and TrainingArguments() by itself, and it
# hard-codes learning_rate=2e-5. We swap both for tiny wrappers so that
# (a) it uses the data subset we prepared and (b) it uses cfg["lr"].
_state = {"train": None, "val": None, "lr": 2e-5}
_orig_load_data = rb.load_data
_OrigTrainingArguments = rb.TrainingArguments


def _cached_load_data(dominant_cap):
    return _state["train"], _state["val"]


import inspect  # noqa: E402

_TA_PARAMS = inspect.signature(_OrigTrainingArguments.__init__).parameters


def _training_args_with_lr(**kwargs):
    kwargs["learning_rate"] = _state["lr"]
    # transformers >= 5 removed `warmup_ratio`; `warmup_steps` < 1 means the
    # same thing (a ratio of the total steps). Same behaviour on old and new.
    if "warmup_ratio" in kwargs and "warmup_ratio" not in _TA_PARAMS:
        kwargs["warmup_steps"] = kwargs.pop("warmup_ratio")
    return _OrigTrainingArguments(**kwargs)


rb.load_data = _cached_load_data
rb.TrainingArguments = _training_args_with_lr


# ------------------------------------------------------------------ TIMER
# Times ONLY trainer.train() (training, incl. the per-epoch validation that
# Trainer runs inside it) and trainer.predict() (testing). Everything else in
# train_one() (tokenising, loading the model, saving) is outside the timer.
_timer = {"train": 0.0, "test": 0.0}
_orig_make_trainer = rb.make_weighted_trainer


def _timed_make_trainer(class_weights):
    Base = _orig_make_trainer(class_weights)

    class TimedTrainer(Base):
        def train(self, *args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = super().train(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _timer["train"] += time.perf_counter() - t0
            return out

        def predict(self, *args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = super().predict(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _timer["test"] += time.perf_counter() - t0
            return out

    return TimedTrainer


rb.make_weighted_trainer = _timed_make_trainer


# ------------------------------------------------------------------ TODO 1/2
def load_data(train_fraction):
    """Return (train_set, test_set). Keeps only `train_fraction` of the
    training set (stratified by label, fixed seed so every run is identical)."""
    train_df, val_df = _orig_load_data(DOMINANT_CAP)
    if train_fraction < 1.0:
        parts = [
            g.sample(n=max(1, round(len(g) * train_fraction)), random_state=SEED)
            for _, g in train_df.groupby("label")
        ]
        train_df = (
            pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
        )
    return train_df, val_df


# ------------------------------------------------------------------ TODO 2/2
def train_and_evaluate(cfg, train_set, test_set, epochs):
    """Fine-tune one model with cfg (lr, batch_size, model) using
    run_bakeoff.train_one(), then evaluate. Returns the macro-F1 score."""
    key = MODEL_KEYS[cfg["model"]]
    _state["train"], _state["val"], _state["lr"] = train_set, test_set, cfg["lr"]
    _timer["train"] = _timer["test"] = 0.0
    row = rb.train_one(
        key,
        rb.MODELS[key],
        epochs,
        cfg["batch_size"],
        DOMINANT_CAP,
        LABEL_SMOOTHING,
        seed=SEED,
        save_suffix="_bench",     # so it never overwrites your real bakeoff models
    )
    return float(row["macro_f1"])


# ------------------------------------------------------------------ helpers
def sync():
    """GPU work is asynchronous: wait for it before reading the clock."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def hardware():
    info = {
        "cpu": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    return info


def run_once(n_configs, fraction):
    sync(); t0 = time.perf_counter()
    train_set, test_set = load_data(fraction)
    sync(); t_data = time.perf_counter() - t0

    per_config, total = [], 0.0
    for cfg in GRID[:n_configs]:                 # <-- the sequential loop
        sync(); c0 = time.perf_counter()
        f1 = train_and_evaluate(cfg, train_set, test_set, EPOCHS)
        sync(); wall = time.perf_counter() - c0
        t_train, t_test = _timer["train"], _timer["test"]
        timed = t_train + t_test                 # training + testing ONLY
        total += timed
        per_config.append({
            "cfg": cfg,
            "seconds": round(timed, 2),          # what we report
            "train_s": round(t_train, 2),
            "test_s": round(t_test, 2),
            "preprocess_other_s": round(wall - timed, 2),  # NOT counted
            "macro_f1": f1,
        })

    return {
        "n_configs": n_configs,
        "train_fraction": fraction,
        "total_s": round(total, 2),
        "data_s": round(t_data, 2),
        "per_config": per_config,
    }


def main():
    torch.manual_seed(SEED)
    hw = hardware()
    print("HARDWARE:", json.dumps(hw, indent=2))

    results = []
    for fraction in TRAIN_FRACTIONS:
        for n in N_CONFIGS_LIST:
            runs = [run_once(n, fraction) for _ in range(REPEATS)]
            totals = [r["total_s"] for r in runs]
            summary = {
                "n_configs": n,
                "train_fraction": fraction,
                "mean_s": round(statistics.mean(totals), 2),
                "std_s": round(statistics.pstdev(totals), 2),
                "runs": runs,
            }
            results.append(summary)
            print(f"configs={n:2d} fraction={fraction:.2f} "
                  f"mean={summary['mean_s']}s std={summary['std_s']}s")

    out = f"results_{MEMBER}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"member": MEMBER, "hardware": hw, "results": results}, f,
                  ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
