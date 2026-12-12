
"""
ARTI 503 - Assignment 2: Race Conditions, Synchronization, and Scalability.

This experiment reproduces shared resources used by run_bakeoff.py /
benchmark_sequential.py, while replacing slow BERT training with a
lightweight CPU-bound stand-in.

IMPORTANT:
The CPU-bound stand-in demonstrates synchronization behavior.
It does NOT measure actual BERT training performance.

Experiments:
  Exp 1: Shared counter + shared best score
  Exp 2: Appending rows to a shared bakeoff_results.csv file
  Exp 3: Writing model outputs to shared or unique folders

Versions:
  sequential          : Single-process baseline
  race                : Shared state without protection
  critical            : multiprocessing.Lock protects updates
  synchronized_value  : multiprocessing.Value with its built-in lock
  reduction           : Workers return local results; parent combines them
  safe (Exp 3 only)   : Unique folder per configuration

Run (recommended, from a terminal):
  python PCA_Code.py fadak

Output:
  results_race_<member>.json
  scaling_<member>.png (if matplotlib is installed)
"""

import csv
import json
import multiprocessing as mp
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path


# Jupyter passes "-f <kernel.json>" in sys.argv, so ignore arguments
# that start with "-". Change DEFAULT_MEMBER to your own name.
DEFAULT_MEMBER = "fadak"
MEMBER = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
    else DEFAULT_MEMBER
)

# Number of worker processes, not necessarily physical CPU cores.
WORKERS_LIST = [1, 2, 4, 8]

# True  -> always test 1, 2, 4 and 8 worker processes, even if the machine
#          has fewer logical cores (extra workers then share cores; this is
#          called oversubscription and is marked in the results).
# False -> only test worker counts <= os.cpu_count().
FORCE_ALL_WORKERS = True

REPEATS = 3
N_TASKS = 8
STEPS = 20000
JITTER = 0.002

# Exp 1 only: wider window between "check best" and "write best", so the
# lost update on the shared best score is more likely to be observed.
BEST_JITTER = 0.02

# Fixed amount of CPU work per task (~0.05 s on a typical laptop core).
# It is a fixed NUMBER OF ITERATIONS, not a fixed wall-clock time, so if
# several processes share one core they really take longer.
SPIN_ITERS = 30000


# Same grid as benchmark_sequential.py
GRID = [
    {"model": "camelbert-mix", "lr": 2e-5, "batch_size": 16},
    {"model": "camelbert-mix", "lr": 3e-5, "batch_size": 16},
    {"model": "camelbert-mix", "lr": 2e-5, "batch_size": 32},
    {"model": "camelbert-mix", "lr": 3e-5, "batch_size": 32},
    {"model": "marbert",       "lr": 2e-5, "batch_size": 16},
    {"model": "marbert",       "lr": 3e-5, "batch_size": 16},
    {"model": "arabertv02",    "lr": 2e-5, "batch_size": 16},
    {"model": "arabertv02",    "lr": 3e-5, "batch_size": 16},
]


def score_of(i):
    """Deterministic fake macro-F1. Configuration 7 is the best."""
    return round(0.70 + 0.02 * i, 4)


def spin(iterations):
    """
    CPU-bound stand-in for a small amount of computation.

    A fixed amount of work is done. (Spinning until a wall-clock deadline
    would finish on time even when processes share a core, which makes
    speed-up look better than the hardware allows.)
    """
    x = 0
    for _ in range(iterations):
        x += busy()
    return x


def busy():
    x = 0
    for k in range(40):
        x += k * k
    return x


_G = {}


def _init(shared):
    _G.update(shared)


def _noop(_):
    return 0


# ======================================================================
# EXP 1: Shared counter + shared best score
# ======================================================================

def _task1(args):
    mode, i, steps = args
    g = _G

    f1 = score_of(i)
    local = 0

    for _ in range(steps):
        busy()

        if mode == "race":
            # Unsafe read-modify-write operation.
            g["counter"].value += 1

        elif mode == "critical":
            with g["lock"]:
                g["counter"].value += 1

        elif mode == "synchronized_value":
            # multiprocessing.Value protects access using its own lock.
            with g["acounter"].get_lock():
                g["acounter"].value += 1

        else:
            # Reduction: each worker updates its own local counter.
            local += 1

    # Shared "best model so far" update.
    if mode == "race":
        if f1 > g["best"].value:
            time.sleep(BEST_JITTER)
            g["best"].value = f1

    elif mode == "critical":
        with g["lock"]:
            if f1 > g["best"].value:
                time.sleep(BEST_JITTER)
                g["best"].value = f1

    elif mode == "synchronized_value":
        with g["abest"].get_lock():
            if f1 > g["abest"].value:
                time.sleep(BEST_JITTER)
                g["abest"].value = f1

    return local, f1


def run_exp1(mode, workers):
    expected = N_TASKS * STEPS
    true_best = max(score_of(i) for i in range(N_TASKS))

    # Tasks are submitted in REVERSE order (best configuration first).
    # With the original order the best configuration always wrote last,
    # so a lost update on "best" could never be observed. In reverse
    # order, two workers can read the same old "best", and a weaker
    # configuration may overwrite a stronger one after the sleep(JITTER).
    tasks = [
        (mode if mode != "sequential" else "reduction", i, STEPS)
        for i in reversed(range(N_TASKS))
    ]

    if mode == "sequential":
        t0 = time.perf_counter()
        res = [_task1(t) for t in tasks]
        dt = time.perf_counter() - t0

        counter = sum(r[0] for r in res)
        best = max(r[1] for r in res)

    else:
        shared = {
            "counter": mp.RawValue("i", 0),
            "best": mp.RawValue("d", 0.0),
            "lock": mp.Lock(),
            "acounter": mp.Value("i", 0),
            "abest": mp.Value("d", 0.0),
        }

        with mp.Pool(
            workers,
            initializer=_init,
            initargs=(shared,)
        ) as pool:

            # Warm-up is excluded from the measured time.
            pool.map(_noop, range(workers))

            t0 = time.perf_counter()
            res = pool.map(_task1, tasks, chunksize=1)
            dt = time.perf_counter() - t0

        if mode in ("race", "critical"):
            counter = shared["counter"].value
            best = shared["best"].value

        elif mode == "synchronized_value":
            counter = shared["acounter"].value
            best = shared["abest"].value

        else:
            counter = sum(r[0] for r in res)
            best = max(r[1] for r in res)

    correct = (
        counter == expected
        and abs(best - true_best) < 1e-9
    )

    details = f"counter={counter}/{expected}, best={best}/{true_best}"

    return dt, correct, details


# ======================================================================
# EXP 2: Appending rows to a shared results CSV
# ======================================================================

FIELDS = ["id", "model", "macro_f1"]


def append_row(path, row):
    """
    Same basic logic as append_result():
    check whether the file exists, then write the row.
    """

    file_exists = path.exists()

    # Widens the check-then-act window to demonstrate the race.
    time.sleep(JITTER)

    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def _task2(args):
    mode, i, path = args
    path = Path(path)

    spin(SPIN_ITERS)

    row = {
        "id": i,
        "model": GRID[i]["model"],
        "macro_f1": score_of(i)
    }

    if mode == "race":
        append_row(path, row)

    elif mode == "critical":
        with _G["lock"]:
            append_row(path, row)

    else:
        # Reduction: return the row to the parent process.
        return row

    return None


def run_exp2(mode, workers):
    tmp = Path(tempfile.mkdtemp())
    path = tmp / "bakeoff_results.csv"

    tasks = [
        (mode if mode != "sequential" else "reduction", i, str(path))
        for i in range(N_TASKS)
    ]

    try:
        if mode == "sequential":
            t0 = time.perf_counter()

            rows = [_task2(t) for t in tasks]

            # Single process writes all returned rows.
            for row in rows:
                append_row(path, row)

            dt = time.perf_counter() - t0

        else:
            with mp.Pool(
                workers,
                initializer=_init,
                initargs=({"lock": mp.Lock()},)
            ) as pool:

                pool.map(_noop, range(workers))

                t0 = time.perf_counter()

                rows = pool.map(_task2, tasks, chunksize=1)

                if mode == "reduction":
                    # Parent is the only process writing to the CSV.
                    for row in rows:
                        append_row(path, row)

                dt = time.perf_counter() - t0

        lines = (
            path.read_text(encoding="utf-8").splitlines()
            if path.exists()
            else []
        )

        headers = sum(1 for line in lines if line.startswith("id,"))
        data = len(lines) - headers

        correct = headers == 1 and data == N_TASKS

        details = (
            f"header_lines={headers} (want 1), "
            f"data_rows={data} (want {N_TASKS})"
        )

        return dt, correct, details

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================
# EXP 3: Model output folders
# ======================================================================

def _task3(args):
    """
    NOTE: in "race" mode the folder name only contains the model name, so
    configurations of the same model ALWAYS share one folder and overwrite
    each other's model.txt -- even with a single worker. This is a shared
    resource conflict (naming collision), not a timing-dependent race:
    the result is wrong every time, not only sometimes.
    """
    mode, i, root = args

    cfg = GRID[i]

    name = f"{cfg['model']}_bench"

    if mode == "safe":
        # Each configuration gets its own output folder.
        name = (
            f"{cfg['model']}_lr{cfg['lr']}_"
            f"bs{cfg['batch_size']}_bench"
        )

    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)

    spin(SPIN_ITERS)

    (folder / "model.txt").write_text(
        f"cfg{i}",
        encoding="utf-8"
    )

    return None


def run_exp3(mode, workers):
    root = Path(tempfile.mkdtemp())

    tasks = [
        (mode if mode != "sequential" else "safe", i, str(root))
        for i in range(N_TASKS)
    ]

    try:
        if mode == "sequential":
            t0 = time.perf_counter()

            for task in tasks:
                _task3(task)

            dt = time.perf_counter() - t0

        else:
            with mp.Pool(workers) as pool:
                pool.map(_noop, range(workers))

                t0 = time.perf_counter()
                pool.map(_task3, tasks, chunksize=1)
                dt = time.perf_counter() - t0

        survivors = {
            p.read_text(encoding="utf-8")
            for p in root.glob("*/model.txt")
        }

        correct = len(survivors) == N_TASKS

        details = f"models kept={len(survivors)}/{N_TASKS}"

        return dt, correct, details

    finally:
        shutil.rmtree(root, ignore_errors=True)


# ======================================================================
# EXPERIMENT CONFIGURATION
# ======================================================================

EXPERIMENTS = {
    "exp1_counter_and_best": (
        run_exp1,
        ["race", "critical", "synchronized_value", "reduction"]
    ),

    "exp2_results_csv": (
        run_exp2,
        ["race", "critical", "reduction"]
    ),

    "exp3_output_folder": (
        run_exp3,
        ["race", "safe"]
    ),
}


# ======================================================================
# HARDWARE INFORMATION
# ======================================================================

def hardware():
    info = {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version()
    }

    try:
        import psutil

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(
            psutil.virtual_memory().total / 1e9,
            1
        )

    except ImportError:
        pass

    return info


# ======================================================================
# MAIN
# ======================================================================

def main():
    hw = hardware()

    print("HARDWARE:")
    print(json.dumps(hw, indent=2))

    max_workers = os.cpu_count() or 1

    if FORCE_ALL_WORKERS:
        workers_list = list(WORKERS_LIST)
    else:
        workers_list = [w for w in WORKERS_LIST if w <= max_workers]

    print("\nTesting worker processes:", workers_list)
    print("Logical cores available:", max_workers)

    if any(w > max_workers for w in workers_list):
        print(
            "NOTE: worker counts above", max_workers,
            "are oversubscribed (more processes than logical cores)."
        )

    out = {
        "member": MEMBER,
        "hardware": hw,
        "workers_tested": workers_list,
        "experiments": {}
    }

    for name, (fn, modes) in EXPERIMENTS.items():

        print(f"\n=== {name} ===")

        rows = []
        times = []
        det = ""
        seq_correct = 0

        # Sequential baseline (correctness is checked, not assumed).
        for _ in range(REPEATS):
            dt, ok, current_det = fn("sequential", 1)
            times.append(dt)
            seq_correct += ok
            if not ok or not det:
                det = current_det

        base = statistics.mean(times)

        rows.append({
            "version": "sequential",
            "workers": 1,
            "mean_s": round(base, 3),
            "std_s": round(statistics.pstdev(times), 3),
            "correct_runs": f"{seq_correct}/{REPEATS}",
            "speedup": 1.0,
            "raw_speedup": 1.0,
            "oversubscribed": False,
            "example": det
        })

        print(
            f"{'sequential':<22s} w=1  {base:7.3f}s  "
            f"speed-up 1.00  correct {seq_correct}/{REPEATS}  | {det}"
        )

        # Parallel and synchronization versions.
        for mode in modes:

            for workers in workers_list:

                run_times = []
                correct_runs = 0
                details = ""

                for _ in range(REPEATS):

                    dt, ok, current_details = fn(mode, workers)

                    run_times.append(dt)
                    correct_runs += ok

                    if not ok or not details:
                        details = current_details

                mean_time = statistics.mean(run_times)
                std_time = statistics.pstdev(run_times)

                raw_speedup = base / mean_time

                # Only report valid speedup if every run is correct.
                valid_speedup = (
                    round(raw_speedup, 2)
                    if correct_runs == REPEATS
                    else None
                )

                rows.append({
                    "version": mode,
                    "workers": workers,
                    "mean_s": round(mean_time, 3),
                    "std_s": round(std_time, 3),
                    "correct_runs": f"{correct_runs}/{REPEATS}",
                    "speedup": valid_speedup,
                    "raw_speedup": round(raw_speedup, 2),
                    "oversubscribed": workers > max_workers,
                    "example": details
                })

                speedup_text = (
                    f"{valid_speedup:.2f}"
                    if valid_speedup is not None
                    else "N/A"
                )

                flag = " (oversub.)" if workers > max_workers else ""

                print(
                    f"{mode:<22s} w={workers}  "
                    f"{mean_time:7.3f}s  "
                    f"speed-up {speedup_text:>4s}  "
                    f"correct {correct_runs}/{REPEATS}  | "
                    f"{details}{flag}"
                )

        out["experiments"][name] = rows

    # Save results to JSON.
    json_file = f"results_race_{MEMBER}.json"

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\nSaved:", json_file)

    # Scaling plot: one panel per experiment.
    try:
        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        titles = {
            "exp1_counter_and_best": "Exp 1 - Counter + best score",
            "exp2_results_csv": "Exp 2 - Results CSV",
            "exp3_output_folder": "Exp 3 - Output folders",
        }

        fig, axes = plt.subplots(
            1, len(EXPERIMENTS), figsize=(5 * len(EXPERIMENTS), 4)
        )

        for ax, (name, (_, modes)) in zip(axes, EXPERIMENTS.items()):
            rows = out["experiments"][name]

            for version in modes:
                points = [
                    (r["workers"], r["speedup"])
                    for r in rows
                    if r["version"] == version
                    and r["speedup"] is not None
                ]

                if points:
                    x_values, y_values = zip(*points)
                    ax.plot(x_values, y_values, marker="o", label=version)
                else:
                    # Never correct -> no valid speed-up; still list it.
                    ax.plot([], [], marker="x", linestyle="none",
                            label=f"{version} (never correct)")

            ax.plot(workers_list, workers_list, "k--", label="ideal")

            if max_workers < max(workers_list):
                ax.axvline(max_workers, color="grey", linestyle=":",
                           label=f"logical cores = {max_workers}")

            ax.set_xticks(workers_list)
            ax.set_xlabel("Number of worker processes")
            ax.set_ylabel("Valid speed-up vs sequential")
            ax.set_title(titles.get(name, name))
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

        fig.tight_layout()

        plot_file = f"scaling_{MEMBER}.png"
        fig.savefig(plot_file, dpi=150)

        plt.close(fig)

        print("Saved:", plot_file)

    except ImportError:
        print(
            "\nMatplotlib is not installed. "
            "Plot skipped. Install it using: pip install matplotlib"
        )


if __name__ == "__main__":
    mp.freeze_support()
    main()
