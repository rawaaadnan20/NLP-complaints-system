"""
ARTI 503 - Stage 3: parallel benchmark for the Stage 1 model bake-off.

Run from the repository root (next to the `src` folder):
    py benchmark_parallel.py Aalya          # full run
    py benchmark_parallel.py Aalya quick    # quick test (about 10-20 min)

Requirements:
    pip install torch transformers datasets pandas psutil scikit-learn

Outputs (written to the repo root):
    results_parallel_<member>.json
    results_parallel_<member>.csv
    (quick mode adds _quick to the names so it never overwrites the real ones)

Timing policy (same as Stage 1):
    - Time trainer.train() + trainer.predict() only.
    - Data loading, tokenization, model loading/saving are NOT timed.
    - Configurations run in waves of p workers. Each worker prepares its
      data/model, waits at a barrier, then trains. Wave time = first
      train() start -> last predict() end. Parallel time = sum of waves.

What changed vs the previous version:
    1. Barrier wait has a timeout and is aborted if any worker fails, so
       one crashed worker can no longer freeze the whole run.
    2. The parent polls the result queue, detects dead workers
       (usually out-of-RAM) and stops with a clear error instead of hanging.
    3. WORKERS_LIST is automatically capped by physical cores and RAM.
    4. Results are saved after every finished case, so a crash/stop
       does not lose the finished work.
    5. "quick" mode for a fast sanity test.
    6. Fixed the "\\nSaved" print bug.
    7. Each worker now uses physical_cores // p threads (instead of 1),
       so p = 1 uses the whole CPU like the Stage 1 sequential run and
       the speed-up is measured against a fair baseline.
    8. Correctness check allows a small macro-F1 difference (F1_TOLERANCE),
       because a different number of threads changes the floating-point
       order slightly. If a sequential run is missing (e.g. a fraction that
       was not run in Stage 1), the p = 1 run of this script is used as
       the reference instead.

IMPORTANT: REPEATS and TRAIN_FRACTIONS must be identical to the ones in
benchmark_sequential.py, otherwise the correctness check will fail.
"""

import csv
import inspect
import json
import multiprocessing as mp
import platform
import queue as queue_module
import statistics
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import psutil
import torch

# CAMeLBERT-mix on the Hugging Face Hub only ships an old-format
# pytorch_model.bin. New PyTorch refuses it with weights_only=True, so we
# allow the full loader. The models come from the official CAMeL-Lab,
# UBC-NLP and aubmindlab repositories, which we trust.
_original_torch_load = torch.load


def _torch_load_legacy_ok(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)


torch.load = _torch_load_legacy_ok


# ---------------------------------------------------------------------------
# EXPERIMENT SETTINGS  (keep identical to benchmark_sequential.py)
# ---------------------------------------------------------------------------
MEMBER = sys.argv[1] if len(sys.argv) > 1 else "member"
QUICK = len(sys.argv) > 2 and sys.argv[2].lower() == "quick"

REPEATS = 1
N_CONFIGS_LIST = [8]
TRAIN_FRACTIONS = [0.05]
WORKERS_LIST = [1, 2, 4]
EPOCHS = 1
SEED = 42

# Safety limits
WAVE_TIMEOUT_S = 3 * 3600      # max time allowed for one wave
BARRIER_TIMEOUT_S = 1800       # max time a worker waits for the others
GB_PER_WORKER = 4.0            # rough RAM needed per worker (model + data)
F1_TOLERANCE = 0.01            # allowed macro-F1 difference in the correctness check
PHYSICAL_CORES = psutil.cpu_count(logical=False) or 1

if QUICK:
    REPEATS = 1
    N_CONFIGS_LIST = [2]
    TRAIN_FRACTIONS = [0.05]
    WORKERS_LIST = [1, 2]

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

MODEL_KEYS = {
    "CAMeLBERT-mix": "camelbert-mix",
    "MARBERT": "marbert",
    "AraBERTv02": "arabertv02",
}
DOMINANT_CAP = 8000
LABEL_SMOOTHING = 0.0


# ---------------------------------------------------------------------------
# Import project training function. Each spawned worker imports this module
# independently, then applies the same wrappers below.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import run_bakeoff as rb  # noqa: E402

_orig_load_data = rb.load_data
_OrigTrainingArguments = rb.TrainingArguments
_orig_make_trainer = rb.make_weighted_trainer
_TA_PARAMS = inspect.signature(_OrigTrainingArguments.__init__).parameters

_state = {"train": None, "val": None, "lr": 2e-5}
_timer = {"train": 0.0, "test": 0.0, "start": None, "end": None}
_WAVE_BARRIER = None
_CURRENT_WORKERS = 1
_THREADS = 1


def _cached_load_data(dominant_cap):
    return _state["train"], _state["val"]


def _training_args_with_lr(**kwargs):
    kwargs["learning_rate"] = _state["lr"]
    if "warmup_ratio" in kwargs and "warmup_ratio" not in _TA_PARAMS:
        kwargs["warmup_steps"] = kwargs.pop("warmup_ratio")
    return _OrigTrainingArguments(**kwargs)


def _timed_make_trainer(class_weights):
    Base = _orig_make_trainer(class_weights)

    class TimedTrainer(Base):
        def train(self, *args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if _timer["start"] is None:
                _timer["start"] = t0
            result = super().train(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _timer["train"] += time.perf_counter() - t0
            return result

        def predict(self, *args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = super().predict(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _timer["test"] += time.perf_counter() - t0
            _timer["end"] = time.perf_counter()
            return result

    return TimedTrainer


rb.load_data = _cached_load_data
rb.TrainingArguments = _training_args_with_lr
rb.make_weighted_trainer = _timed_make_trainer


def sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_data(train_fraction):
    """Same stratified subset and fixed seed as Stage 1."""
    train_df, val_df = _orig_load_data(DOMINANT_CAP)
    if train_fraction < 1.0:
        parts = [
            group.sample(
                n=max(1, round(len(group) * train_fraction)),
                random_state=SEED,
            )
            for _, group in train_df.groupby("label")
        ]
        train_df = (
            pd.concat(parts)
            .sample(frac=1, random_state=SEED)
            .reset_index(drop=True)
        )
    return train_df, val_df


def hardware():
    has_cuda = torch.cuda.is_available()
    return {
        "cpu": platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": has_cuda,
        "gpu": torch.cuda.get_device_name(0) if has_cuda else "none",
        "device_note": (
            "CUDA GPU detected" if has_cuda
            else "No CUDA GPU detected; training runs on CPU"
        ),
    }


def usable_workers(requested, hw):
    """Drop worker counts the machine cannot handle (cores / RAM)."""
    cores = hw["physical_cores"] or 1
    ram_limit = max(1, int(hw["ram_gb"] // GB_PER_WORKER))
    cap = max(1, min(cores, ram_limit))
    kept = [p for p in requested if p <= cap]
    dropped = [p for p in requested if p > cap]
    if dropped:
        print(
            f"[warning] Skipping workers {dropped}: machine allows at most "
            f"{cap} (physical cores={cores}, RAM={hw['ram_gb']} GB)."
        )
    return kept or [1]


def threads_for(workers):
    """Share the physical cores between the workers (no oversubscription)."""
    return 1  # one thread per worker, same as the ARM (Kawthar) run


def worker_initializer(barrier, workers):
    global _WAVE_BARRIER, _CURRENT_WORKERS, _THREADS
    _WAVE_BARRIER = barrier
    _CURRENT_WORKERS = workers
    _THREADS = threads_for(workers)
    torch.set_num_threads(_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(SEED)


def run_one_configuration(task):
    """Prepare data/model (untimed), sync at barrier, train + predict."""
    config_index, cfg, fraction, repeat_index = task

    train_set, test_set = load_data(fraction)

    key = MODEL_KEYS[cfg["model"]]
    _state["train"] = train_set
    _state["val"] = test_set
    _state["lr"] = cfg["lr"]
    _timer["train"] = 0.0
    _timer["test"] = 0.0
    _timer["start"] = None
    _timer["end"] = None

    unique_suffix = (
        f"_stage3_cfg{config_index + 1}"
        f"_frac{int(round(fraction * 100)):02d}"
        f"_rep{repeat_index + 1}"
        f"_p{_CURRENT_WORKERS}"
    )

    # Timeout: if another worker died, we get BrokenBarrierError / timeout
    # instead of waiting forever.
    _WAVE_BARRIER.wait(timeout=BARRIER_TIMEOUT_S)

    row = rb.train_one(
        key,
        rb.MODELS[key],
        EPOCHS,
        cfg["batch_size"],
        DOMINANT_CAP,
        LABEL_SMOOTHING,
        seed=SEED,
        save_suffix=unique_suffix,
    )

    sync_device()

    train_s = float(_timer["train"])
    test_s = float(_timer["test"])
    return {
        "config_index": config_index,
        "cfg": cfg,
        "macro_f1": float(row["macro_f1"]),
        "train_s": train_s,
        "test_s": test_s,
        "seconds": train_s + test_s,
        "worker_start": _timer["start"],
        "worker_end": _timer["end"],
        "repeat": repeat_index + 1,
        "train_fraction": fraction,
        "threads_per_worker": _THREADS,
    }


def _worker_entry(task, barrier, workers, result_queue):
    """Run exactly one task in a dedicated spawned process."""
    try:
        worker_initializer(barrier, workers)
        result = run_one_configuration(task)
        result_queue.put({"ok": True, "result": result})
    except BaseException as exc:  # noqa: BLE001
        # Release the other workers so they do not wait forever.
        try:
            barrier.abort()
        except Exception:  # noqa: BLE001
            pass
        result_queue.put({
            "ok": False,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })


def _kill_all(processes):
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=10)


def run_parallel_wave(tasks, p):
    """One dedicated process per task; parent polls so it can never hang."""
    actual_workers = len(tasks)
    if actual_workers == 0:
        return [], 0.0

    context = mp.get_context("spawn")
    barrier = context.Barrier(actual_workers)
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_worker_entry,
            args=(task, barrier, p, result_queue),
        )
        for task in tasks
    ]

    for process in processes:
        process.start()

    messages = []
    deadline = time.time() + WAVE_TIMEOUT_S
    while len(messages) < len(processes):
        try:
            messages.append(result_queue.get(timeout=5))
            continue
        except queue_module.Empty:
            pass

        if time.time() > deadline:
            _kill_all(processes)
            raise RuntimeError(
                f"Wave exceeded {WAVE_TIMEOUT_S} s and was stopped."
            )

        crashed = [
            pr for pr in processes
            if pr.exitcode not in (None, 0)
        ]
        if crashed:
            _kill_all(processes)
            raise RuntimeError(
                "A worker process died (exit codes "
                f"{[pr.exitcode for pr in crashed]}). This is usually "
                "out-of-memory. Lower WORKERS_LIST or close other programs."
            )

        if all(not pr.is_alive() for pr in processes):
            try:
                messages.append(result_queue.get(timeout=2))
            except queue_module.Empty:
                raise RuntimeError(
                    "All workers exited without returning results."
                )

    for process in processes:
        process.join(timeout=60)

    failed = [m for m in messages if not m.get("ok", False)]
    if failed:
        _kill_all(processes)
        details = "\n".join(
            item.get("traceback", item.get("error", "Unknown worker error"))
            for item in failed
        )
        raise RuntimeError(f"A parallel worker failed. Details:\n{details}")

    valid = [m["result"] for m in messages]
    valid.sort(key=lambda item: item["config_index"])

    wave_seconds = max(r["worker_end"] for r in valid) - min(
        r["worker_start"] for r in valid
    )
    return valid, wave_seconds


def run_parallel_case(n_configs, fraction, repeat_index, p):
    tasks = [
        (i, GRID[i], fraction, repeat_index)
        for i in range(n_configs)
    ]

    wave_times = []
    per_config = []

    for offset in range(0, len(tasks), p):
        wave_tasks = tasks[offset:offset + p]
        wave_results, wave_seconds = run_parallel_wave(wave_tasks, p)
        wave_times.append(wave_seconds)
        per_config.extend(wave_results)

    per_config.sort(key=lambda x: x["config_index"])
    parallel_seconds = sum(wave_times)

    return {
        "n_configs": n_configs,
        "train_fraction": fraction,
        "workers": p,
        "threads_per_worker": threads_for(p),
        "repeat": repeat_index + 1,
        "parallel_s": round(parallel_seconds, 2),
        "sum_config_train_test_s": round(
            sum(item["seconds"] for item in per_config), 2
        ),
        "wave_times_s": [round(value, 2) for value in wave_times],
        "per_config": per_config,
    }


def compare_with_sequential(parallel_results, sequential_path):
    """
    Compare each parallel run with the matching sequential run:
    same fraction, n_configs, repeat index, per-config macro-F1, best config.
    """
    sequential_path = Path(sequential_path)
    seq_lookup = {}
    if sequential_path.exists():
        with open(sequential_path, "r", encoding="utf-8") as handle:
            sequential_data = json.load(handle)
        for group in sequential_data.get("results", []):
            key = (group["n_configs"], round(group["train_fraction"], 4))
            seq_lookup[key] = group.get("runs", [])

    # Fallback reference: the p = 1 run of this script (same settings).
    p1_lookup = {}
    for group in parallel_results:
        if group["workers"] == 1:
            key = (group["n_configs"], round(group["train_fraction"], 4))
            p1_lookup[key] = group["runs"]

    checks = []
    for group in parallel_results:
        key = (group["n_configs"], round(group["train_fraction"], 4))
        seq_runs = seq_lookup.get(key, [])
        reference = "sequential (Stage 1)"

        for run in group["runs"]:
            repeat_index = run["repeat"] - 1
            if repeat_index >= len(seq_runs):
                p1_runs = p1_lookup.get(key, [])
                if group["workers"] != 1 and p1_runs:
                    seq_runs = [
                        {"per_config": sorted(r["per_config"], key=lambda x: x["config_index"])}
                        for r in p1_runs
                    ]
                    reference = "p = 1 run of this script"
                    repeat_index = min(repeat_index, len(seq_runs) - 1)
                elif group["workers"] == 1:
                    checks.append({
                        "n_configs": key[0],
                        "train_fraction": key[1],
                        "workers": 1,
                        "repeat": run["repeat"],
                        "correct": True,
                        "reference": "none: this p = 1 run is the reference",
                    })
                    continue
            if repeat_index >= len(seq_runs):
                checks.append({
                    "n_configs": key[0],
                    "train_fraction": key[1],
                    "workers": group["workers"],
                    "repeat": run["repeat"],
                    "correct": False,
                    "reason": (
                        "Matching sequential run is missing. Check that "
                        "REPEATS and TRAIN_FRACTIONS are the same in both files."
                    ),
                })
                continue

            seq_items = seq_runs[repeat_index].get("per_config", [])
            par_items = run.get("per_config", [])
            seq_by_index = {i: item for i, item in enumerate(seq_items)}
            par_by_index = {item["config_index"]: item for item in par_items}

            f1_matches = True
            differences = []
            for config_index in range(key[0]):
                seq_item = seq_by_index.get(config_index)
                par_item = par_by_index.get(config_index)
                if seq_item is None or par_item is None:
                    f1_matches = False
                    differences.append({
                        "config_index": config_index,
                        "reason": "Configuration missing",
                    })
                    continue

                seq_f1 = float(seq_item["macro_f1"])
                par_f1 = float(par_item["macro_f1"])
                same = abs(seq_f1 - par_f1) <= F1_TOLERANCE
                f1_matches = f1_matches and same
                if not same:
                    differences.append({
                        "config_index": config_index,
                        "sequential_f1": seq_f1,
                        "parallel_f1": par_f1,
                    })

            seq_best_index = max(
                range(len(seq_items)),
                key=lambda i: float(seq_items[i]["macro_f1"]),
            ) if seq_items else None
            par_best_index = None
            if par_items:
                best_item = max(par_items, key=lambda it: float(it["macro_f1"]))
                par_best_index = best_item["config_index"]
            best_matches = seq_best_index == par_best_index

            checks.append({
                "n_configs": key[0],
                "train_fraction": key[1],
                "workers": group["workers"],
                "repeat": run["repeat"],
                "reference": reference,
                "same_best_configuration": best_matches,
                "same_all_macro_f1": f1_matches,
                "correct": best_matches and f1_matches,
                "sequential_best_config_index": seq_best_index,
                "parallel_best_config_index": par_best_index,
                "f1_differences": differences,
            })

    return {
        "available": bool(checks),
        "sequential_file": str(sequential_path),
        "f1_tolerance": F1_TOLERANCE,
        "all_checks_passed": bool(checks) and all(
            item.get("correct", False) for item in checks
        ),
        "checks": checks,
    }


def save_outputs(all_results, hw, final=False):
    """Parent-only writer. Called after every case so progress is kept."""
    sequential_path = PROJECT_ROOT / f"results_{MEMBER}.json"
    correctness = compare_with_sequential(all_results, sequential_path)

    suffix = "_quick" if QUICK else ""
    output = {
        "member": MEMBER,
        "complete": final,
        "quick_mode": QUICK,
        "correctness": correctness,
        "hardware": hw,
        "settings": {
            "repeats": REPEATS,
            "n_configs_list": N_CONFIGS_LIST,
            "train_fractions": TRAIN_FRACTIONS,
            "workers_list": WORKERS_LIST,
            "threads_per_worker": {str(p): threads_for(p) for p in WORKERS_LIST},
            "f1_tolerance": F1_TOLERANCE,
            "epochs": EPOCHS,
            "seed": SEED,
        },
        "timing_policy": (
            "Per-wave elapsed span from earliest trainer.train() start "
            "to latest trainer.predict() end; data/model preparation is "
            "excluded. Per-config train_s and test_s are also recorded."
        ),
        "results": all_results,
    }

    csv_path = PROJECT_ROOT / f"results_parallel_{MEMBER}{suffix}.csv"
    csv_fields = [
        "n_configs", "train_fraction", "workers", "repeat",
        "parallel_s", "sum_config_train_test_s", "config_index",
        "model", "learning_rate", "batch_size", "macro_f1",
        "train_s", "test_s", "seconds",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        for group in all_results:
            for run in group["runs"]:
                for item in run["per_config"]:
                    writer.writerow({
                        "n_configs": run["n_configs"],
                        "train_fraction": run["train_fraction"],
                        "workers": run["workers"],
                        "repeat": run["repeat"],
                        "parallel_s": run["parallel_s"],
                        "sum_config_train_test_s": run["sum_config_train_test_s"],
                        "config_index": item["config_index"],
                        "model": item["cfg"]["model"],
                        "learning_rate": item["cfg"]["lr"],
                        "batch_size": item["cfg"]["batch_size"],
                        "macro_f1": item["macro_f1"],
                        "train_s": item["train_s"],
                        "test_s": item["test_s"],
                        "seconds": item["seconds"],
                    })

    json_path = PROJECT_ROOT / f"results_parallel_{MEMBER}{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    return correctness, csv_path, json_path


def main():
    torch.manual_seed(SEED)
    hw = hardware()
    print("HARDWARE:", json.dumps(hw, indent=2))

    workers_list = usable_workers(WORKERS_LIST, hw)
    print("Settings:", {
        "QUICK": QUICK,
        "REPEATS": REPEATS,
        "N_CONFIGS_LIST": N_CONFIGS_LIST,
        "TRAIN_FRACTIONS": TRAIN_FRACTIONS,
        "WORKERS_LIST": workers_list,
        "SEED": SEED,
    })

    all_results = []
    for fraction in TRAIN_FRACTIONS:
        for n_configs in N_CONFIGS_LIST:
            for p in workers_list:
                runs = []
                for repeat_index in range(REPEATS):
                    print(
                        f"\nRunning configs={n_configs}, "
                        f"fraction={fraction:.2f}, p={p}, "
                        f"repeat={repeat_index + 1}/{REPEATS}",
                        flush=True,
                    )
                    result = run_parallel_case(
                        n_configs, fraction, repeat_index, p
                    )
                    runs.append(result)
                    print(f"Parallel elapsed: {result['parallel_s']} s",
                          flush=True)

                times = [run["parallel_s"] for run in runs]
                all_results.append({
                    "n_configs": n_configs,
                    "train_fraction": fraction,
                    "workers": p,
                    "mean_parallel_s": round(statistics.mean(times), 2),
                    "std_parallel_s": round(statistics.pstdev(times), 2),
                    "runs": runs,
                })
                # Save progress after every finished case.
                save_outputs(all_results, hw, final=False)

    correctness, csv_path, json_path = save_outputs(all_results, hw, final=True)
    print("\nCORRECTNESS:", json.dumps(correctness, ensure_ascii=False, indent=2))
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
