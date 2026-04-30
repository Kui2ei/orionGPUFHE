import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE = Path("/home/bfz/PRNG_COMPARE/PNP/Orion-GPUFHE/examples/sweep_outputs")
OUT = BASE / "aespa"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_num(value):
    if value is None or value == "":
        return None
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_rows(path):
    rows = []
    for row in read_csv(path):
        parsed = {k: to_num(v) for k, v in row.items()}
        rows.append(parsed)
    return rows


def save_plot(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_rotkey_share():
    rows = load_rows(OUT / "aespa_rotkey_share_plot_data_20260427.csv")
    rows = sorted(rows, key=lambda r: r["rot_list_limit"])

    x = [r["rot_list_limit"] for r in rows]
    rot = np.array([r["ctx_rotation_keys_cuda_mb"] for r in rows], dtype=float)
    enc = np.array([r["ctx_encode_cache_cuda_mb"] for r in rows], dtype=float)
    other = np.array([r["ctx_other_cuda_mb"] for r in rows], dtype=float)
    share = np.array([r["rot_share_pct"] for r in rows], dtype=float)

    fig, ax1 = plt.subplots(figsize=(11, 6.5))
    ax2 = ax1.twinx()

    width = 7.5
    ax1.bar(x, rot, width=width, color="#b5422c", label="rotation_keys")
    ax1.bar(x, enc, bottom=rot, width=width, color="#d9b34c", label="encode_cache")
    ax1.bar(x, other, bottom=rot + enc, width=width, color="#5f8f6b", label="other_cuda")
    ax2.plot(x, share, color="#263147", marker="o", linewidth=2.2, label="rotkey share %")

    ax1.set_title("AESPA CUDA Context Breakdown vs ROT_LIST_LIMIT\n(logN=16, dnum=1, b=15, levelBudget=(5,5), ENCODE_BS_FFT=1, AUTO_LOAD_KEYS=1)")
    ax1.set_xlabel("ROT_LIST_LIMIT")
    ax1.set_ylabel("CUDA memory (MB)")
    ax2.set_ylabel("Rotation-key share of known CUDA context (%)")
    ax2.set_ylim(35, 75)
    ax1.grid(axis="y", alpha=0.25)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", frameon=False)

    for xi, yi in zip(x, share):
        ax2.text(xi, yi + 0.8, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8, color="#263147")

    save_plot(fig, OUT / "aespa_rotkey_share_20260427.png")


def plot_auto_load_keys_baseline():
    rows = load_rows(BASE / "memory_sweep_summary_20260427_113732.csv")
    rows = sorted(rows, key=lambda r: r["auto_load_keys"])

    labels = ["AUTO_LOAD_KEYS=0", "AUTO_LOAD_KEYS=1"]
    encode_cache = np.array([r["ctx_encode_cache_cuda_mb"] for r in rows], dtype=float)
    rot_cuda = np.array([r["ctx_rotation_keys_cuda_mb"] for r in rows], dtype=float)
    other_cuda = np.array([
        r["ctx_total_known_cuda_mb"] - r["ctx_encode_cache_cuda_mb"] - r["ctx_rotation_keys_cuda_mb"]
        for r in rows
    ], dtype=float)
    rot_cpu = np.array([r["ctx_rotation_keys_cpu_mb"] for r in rows], dtype=float)

    data_rows = []
    for label, r, other in zip(labels, rows, other_cuda):
        data_rows.append({
            "label": label,
            "load_delta_alloc_mb": r["load_delta_alloc_mb"],
            "ctx_total_known_cuda_mb": r["ctx_total_known_cuda_mb"],
            "ctx_encode_cache_cuda_mb": r["ctx_encode_cache_cuda_mb"],
            "ctx_rotation_keys_cuda_mb": r["ctx_rotation_keys_cuda_mb"],
            "ctx_rotation_keys_cpu_mb": r["ctx_rotation_keys_cpu_mb"],
            "ctx_other_cuda_mb": round(float(other), 2),
        })
    write_csv(
        OUT / "aespa_auto_load_keys_baseline_plot_data_20260427.csv",
        list(data_rows[0].keys()),
        data_rows,
    )

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    x = np.arange(len(labels))
    width = 0.58
    ax.bar(x, rot_cuda, width=width, color="#b5422c", label="rotation_keys on CUDA")
    ax.bar(x, encode_cache, bottom=rot_cuda, width=width, color="#d9b34c", label="encode_cache")
    ax.bar(x, other_cuda, bottom=rot_cuda + encode_cache, width=width, color="#5f8f6b", label="other_cuda")

    ax.set_title("AUTO_LOAD_KEYS Baseline A/B\n(logN=16, dnum=1, b=15, levelBudget=(5,5), ENCODE_BS_FFT=1, ROT_LIST_LIMIT=30)")
    ax.set_ylabel("Known CUDA context memory (MB)")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    for xi, total, cpu_rot in zip(x, rot_cuda + encode_cache + other_cuda, rot_cpu):
        ax.text(xi, total + 180, f"CUDA {total:.0f} MB", ha="center", fontsize=9)
        if cpu_rot > 0:
            ax.text(xi, total * 0.47, f"rotkeys stay on CPU\n{cpu_rot:.0f} MB", ha="center", va="center", fontsize=9, color="#4a4a4a")

    save_plot(fig, OUT / "aespa_auto_load_keys_baseline_20260427.png")


def plot_dnum_logn_joint():
    rows = load_rows(BASE / "memory_sweep_summary_20260427_161938.csv")
    rows = [r for r in rows if r["status"] == "ok"]
    rows = sorted(rows, key=lambda r: (r["logN"], r["dnum"]))

    logNs = sorted({r["logN"] for r in rows})
    dnums = sorted({r["dnum"] for r in rows})
    colors = {14: "#4f7bd9", 15: "#c9871e", 16: "#b5422c"}

    data_rows = []
    for r in rows:
        data_rows.append({
            "logN": r["logN"],
            "dnum": r["dnum"],
            "rot_key_count": r["rot_key_count"],
            "load_delta_alloc_mb": r["load_delta_alloc_mb"],
            "ctx_rotation_keys_cuda_mb": r["ctx_rotation_keys_cuda_mb"],
            "ctx_encode_cache_cuda_mb": r["ctx_encode_cache_cuda_mb"],
            "rot_per_key_mb": round(r["ctx_rotation_keys_cuda_mb"] / r["rot_key_count"], 4),
        })
    write_csv(
        OUT / "aespa_logN_dnum_joint_plot_data_20260427.csv",
        list(data_rows[0].keys()),
        data_rows,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    for logN in logNs:
        subset = [r for r in rows if r["logN"] == logN]
        xs = [r["dnum"] for r in subset]
        alloc = [r["load_delta_alloc_mb"] for r in subset]
        per_key = [r["ctx_rotation_keys_cuda_mb"] / r["rot_key_count"] for r in subset]
        ax1.plot(xs, alloc, marker="o", linewidth=2.2, color=colors[logN], label=f"logN={logN}")
        ax2.plot(xs, per_key, marker="o", linewidth=2.2, color=colors[logN], label=f"logN={logN}")

        for x, y in zip(xs, alloc):
            ax1.text(x, y + 170, f"{y:.0f}", ha="center", fontsize=8, color=colors[logN])
        for x, y in zip(xs, per_key):
            ax2.text(x, y + 2.2, f"{y:.1f}", ha="center", fontsize=8, color=colors[logN])

    ax1.set_title("load_fhe_context Alloc Delta vs dnum")
    ax1.set_xlabel("dnum")
    ax1.set_ylabel("Alloc delta (MB)")
    ax1.grid(alpha=0.25)

    ax2.set_title("Loaded Rotation-Key Size Per Key vs dnum")
    ax2.set_xlabel("dnum")
    ax2.set_ylabel("Rotation-key MB per key")
    ax2.grid(alpha=0.25)

    fig.suptitle("AUTO_LOAD_KEYS=1 Joint logN x dnum Study\n(fixed b=13, levelBudget=(5,5), ENCODE_BS_FFT=1, ROT_LIST_LIMIT=30)", fontsize=13)
    ax1.legend(frameon=False)
    ax2.legend(frameon=False)

    save_plot(fig, OUT / "aespa_logN_dnum_joint_20260427.png")


def plot_encode_bs_fft_effect():
    rows = load_rows(OUT / "aespa_memory_report_20260427.combined.csv")
    ok_rows = [r for r in rows if r["status"] == "ok"]
    buckets = defaultdict(list)
    for row in ok_rows:
        buckets[row["encode_bs_fft"]].append(row)

    summary_rows = []
    labels = []
    alloc_avg = []
    enc_avg = []
    elapsed_avg = []
    for key in sorted(buckets):
        items = buckets[key]
        labels.append(f"ENCODE_BS_FFT={key}")
        alloc = sum(r["load_delta_alloc_mb"] for r in items) / len(items)
        enc = sum(r["ctx_encode_cache_cuda_mb"] for r in items) / len(items)
        elapsed = sum(r["load_elapsed_s"] for r in items) / len(items)
        alloc_avg.append(alloc)
        enc_avg.append(enc)
        elapsed_avg.append(elapsed)
        summary_rows.append({
            "encode_bs_fft": key,
            "cases": len(items),
            "avg_load_delta_alloc_mb": round(alloc, 2),
            "avg_ctx_encode_cache_cuda_mb": round(enc, 2),
            "avg_load_elapsed_s": round(elapsed, 2),
        })
    write_csv(
        OUT / "aespa_encode_bs_fft_effect_plot_data_20260427.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )

    fig, ax1 = plt.subplots(figsize=(9.8, 5.8))
    x = np.arange(len(labels))
    width = 0.38
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width / 2, alloc_avg, width=width, color="#b5422c", label="avg alloc delta")
    bars2 = ax1.bar(x + width / 2, enc_avg, width=width, color="#d9b34c", label="avg encode_cache")
    ax2.plot(x, elapsed_avg, color="#263147", marker="o", linewidth=2.0, label="avg elapsed")

    ax1.set_title("ENCODE_BS_FFT Effect Across Selected AESPA Runs")
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Memory (MB)")
    ax2.set_ylabel("Elapsed time (s)")
    ax1.grid(axis="y", alpha=0.25)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{h:.0f}", ha="center", fontsize=9)
    for xi, yi in zip(x, elapsed_avg):
        ax2.text(xi, yi + 1.2, f"{yi:.1f}s", ha="center", fontsize=9, color="#263147")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="upper left")

    save_plot(fig, OUT / "aespa_encode_bs_fft_effect_20260427.png")


def main():
    plot_rotkey_share()
    plot_auto_load_keys_baseline()
    plot_dnum_logn_joint()
    plot_encode_bs_fft_effect()


if __name__ == "__main__":
    main()
