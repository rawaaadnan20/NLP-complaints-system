"""
ARTI 503 - Stage 3: plots for benchmark_parallel.py results.

Run AFTER the experiments, from the repo root, with one JSON file per machine:
    py plot_parallel.py results_parallel_Aalya.json results_parallel_Kawthar.json

For every machine, data size and number of configurations it computes:
    speed-up   = mean time with p = 1 / mean time with p workers
    efficiency = speed-up / p

Output:
    speedup.png, efficiency.png, times.png   (charts for the paper)
    parallel_summary.csv                     (table for the paper)
"""
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def machine_label(data):
    hw = data["hardware"]
    arch = "ARM" if str(hw.get("machine", "")).lower() in ("arm64", "aarch64") else "x86"
    return f"{data['member']} ({arch})"


def summarise(data):
    """Rows of: n_configs, fraction, workers, mean_s, std_s, speedup, efficiency."""
    rows = []
    groups = data["results"]
    for g in groups:
        base = next((b for b in groups if b["workers"] == 1
                     and b["n_configs"] == g["n_configs"]
                     and b["train_fraction"] == g["train_fraction"]), None)
        if base is None:
            continue
        speedup = base["mean_parallel_s"] / g["mean_parallel_s"]
        rows.append({
            "machine": machine_label(data),
            "n_configs": g["n_configs"],
            "train_fraction": g["train_fraction"],
            "workers": g["workers"],
            "mean_s": g["mean_parallel_s"],
            "std_s": g["std_parallel_s"],
            "speedup": round(speedup, 2),
            "efficiency": round(speedup / g["workers"], 2),
        })
    return rows


def main(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows += summarise(json.load(f))
    if not rows:
        sys.exit("No results with a p = 1 run were found.")

    with open("parallel_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved parallel_summary.csv")

    # Charts use the largest problem: the most configurations.
    n_max = max(r["n_configs"] for r in rows)
    chart_rows = [r for r in rows if r["n_configs"] == n_max]
    workers = sorted({r["workers"] for r in chart_rows})
    series = sorted({(r["machine"], r["train_fraction"]) for r in chart_rows})
    machines = sorted({m for m, _ in series})
    markers = ["o", "s", "^", "D"]

    for name, key, ylabel in [
        ("speedup", "speedup", "Speed-up vs. p = 1"),
        ("efficiency", "efficiency", "Parallel efficiency"),
        ("times", "mean_s", "Mean time (s)"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for machine, frac in series:
            pts = sorted((r["workers"], r[key]) for r in chart_rows
                         if r["machine"] == machine and r["train_fraction"] == frac)
            ax.plot([p for p, _ in pts], [v for _, v in pts],
                    marker=markers[machines.index(machine) % len(markers)],
                    linestyle="-" if frac == max(f for _, f in series) else "--",
                    label=f"{machine}, {round(frac * 100)}% data")
        if key == "speedup":
            ax.plot(workers, workers, color="grey", linestyle=":", label="ideal")
        if key == "efficiency":
            ax.axhline(1.0, color="grey", linestyle=":", label="ideal")
            ax.set_ylim(0, 1.15)
        ax.set_xticks(workers)
        ax.set_xlabel("Number of worker processes (p)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{n_max} configurations")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{name}.png", dpi=200)
        plt.close(fig)
        print("saved", f"{name}.png")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: py plot_parallel.py results_parallel_<name>.json [more files ...]")
    main(sys.argv[1:])
